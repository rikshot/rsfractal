#!/usr/bin/env python3
"""
Parse Apple .gputrace export files and print a human-readable performance summary.

Usage: python3 parse_gputrace.py <path/to/app.gputrace>

Parses the binary plists and NSKeyedArchiver structures inside the .gputrace
directory bundle to extract device info, frame timing, shader profiler data,
GPU counter definitions, and per-tile counter samples.
"""

import os
import sys
import plistlib
import struct
import zlib
import datetime


# ---------------------------------------------------------------------------
# NSKeyedArchiver helpers
# ---------------------------------------------------------------------------

def resolve_uid(objects, uid_or_val):
    """Resolve a plistlib.UID reference into the actual object."""
    if isinstance(uid_or_val, plistlib.UID):
        return objects[uid_or_val.data]
    return uid_or_val


def resolve_dict(objects, d):
    """Resolve an NSKeyedArchiver NSDictionary into a plain Python dict."""
    if not isinstance(d, dict):
        return d
    if "NS.keys" in d:
        keys = [resolve_uid(objects, k) for k in d["NS.keys"]]
        vals = [resolve_uid(objects, v) for v in d["NS.objects"]]
        return dict(zip(keys, vals))
    return d


def resolve_array(objects, d):
    """Resolve an NSKeyedArchiver NSArray into a plain Python list."""
    if isinstance(d, dict) and "NS.objects" in d:
        return [resolve_uid(objects, v) for v in d["NS.objects"]]
    if isinstance(d, list):
        return d
    return []


def resolve_string(objects, d):
    """Resolve an NSKeyedArchiver NSString / NSMutableString."""
    if isinstance(d, str):
        return d
    if isinstance(d, dict) and "NS.string" in d:
        return d["NS.string"]
    return str(d)


def load_keyed_archiver(data):
    """
    Load a binary plist that uses NSKeyedArchiver encoding.
    Returns (objects_list, root_object_dict_or_value).
    """
    plist = plistlib.loads(data)
    objects = plist.get("$objects", [])
    top = plist.get("$top", {})
    root_uid = top.get("root")
    if root_uid is None:
        return objects, None
    root = resolve_uid(objects, root_uid)
    return objects, root


def keyed_root_dict(objects, root):
    """Given NSKeyedArchiver root dict, return resolved {key: resolved_value}."""
    result = resolve_dict(objects, root)
    return result if isinstance(result, dict) else {}


# ---------------------------------------------------------------------------
# Metadata parsing
# ---------------------------------------------------------------------------

def parse_metadata(gputrace_dir):
    """Parse the metadata binary plist for device/capture info."""
    path = os.path.join(gputrace_dir, "metadata")
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        d = plistlib.load(f)
    info = {}
    info["app_path"] = (
        d.get("DYCaptureEngine.launch_dictionary", {}).get("path", "")
    )
    info["app_title"] = (
        d.get("DYCaptureEngine.launch_dictionary", {}).get("title", "")
    )
    info["graphics_api"] = d.get("DYCaptureSession.graphics_api", "")
    info["captured_frames"] = d.get(
        "DYCaptureEngine.captured_frames_count", ""
    )

    lib_versions = d.get("DYCaptureSession.library_link_time_versions", {})
    if lib_versions:
        metal_raw = lib_versions.get("Metal", 0)
        if isinstance(metal_raw, int) and metal_raw > 0:
            major = (metal_raw >> 16) & 0xFFFF
            minor = metal_raw & 0xFFFF
            info["metal_linked"] = f"{major}.{minor}"
    return info


# ---------------------------------------------------------------------------
# Expert case config data (frame timing)
# ---------------------------------------------------------------------------

def parse_expert_config(gputrace_dir):
    """Parse (gpu.expert-case-config-data) for frame timing."""
    path = os.path.join(gputrace_dir, "(gpu.expert-case-config-data)")
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        raw = f.read()
    try:
        data = zlib.decompress(raw)
    except zlib.error:
        data = raw
    try:
        plist = plistlib.loads(data)
    except Exception:
        return {}

    objects = plist.get("$objects", [])
    if not objects:
        return {}

    info = {}
    found_timing = False
    found_device = False

    for obj in objects:
        if not isinstance(obj, dict) or "NS.keys" not in obj:
            continue
        d = resolve_dict(objects, obj)
        if not isinstance(d, dict):
            continue

        if not found_timing and ("target fps" in d or "gpu time" in d):
            info["target_fps"] = d.get("target fps")
            info["fps"] = d.get("fps")
            info["fps_min"] = d.get("fps min")
            info["fps_max"] = d.get("fps max")
            info["cpu_time_ns"] = d.get("cpu time")
            info["gpu_time_ns"] = d.get("gpu time")
            found_timing = True

        if not found_device and "metalVersion" in d:
            info["device_name"] = resolve_string(objects, d.get("name", ""))
            info["metal_version"] = resolve_string(
                objects, d.get("metalVersion", "")
            )
            info["os_version"] = resolve_string(
                objects, d.get("version", "")
            )
            info["build"] = resolve_string(objects, d.get("build", ""))
            info["product_type"] = resolve_string(
                objects, d.get("productType", "")
            )
            found_device = True

        if found_timing and found_device:
            break

    return info


# ---------------------------------------------------------------------------
# GPU Profiler Raw parsing
# ---------------------------------------------------------------------------

def parse_gpuprofiler_raw(gputrace_dir):
    """Parse the main gpuprofiler_raw plist."""
    raw_file = None
    for name in os.listdir(gputrace_dir):
        if name.endswith(".gpuprofiler_raw"):
            raw_file = os.path.join(gputrace_dir, name)
            break
    if raw_file is None:
        return {}

    with open(raw_file, "rb") as f:
        plist = plistlib.load(f)

    objects = plist.get("$objects", [])
    root = resolve_uid(objects, plist.get("$top", {}).get("root"))
    if root is None or not isinstance(root, dict):
        return {}

    result = {}
    result["unix_timestamp"] = root.get("unixTimestamp", 0)
    result["gpu_generation"] = root.get("gpuGeneration", 0)
    result["num_blit_calls"] = root.get("numBlitCalls", 0)
    result["version"] = root.get("version", 0)
    result["capture_range_location"] = root.get("captureRangeLocation", 0)
    result["capture_range_length"] = root.get("captureRangeLength", 0)

    trace_name_uid = root.get("traceName")
    if isinstance(trace_name_uid, plistlib.UID):
        result["trace_name"] = resolve_string(
            objects, objects[trace_name_uid.data]
        )
    elif isinstance(trace_name_uid, str):
        result["trace_name"] = trace_name_uid

    strings_ref = root.get("strings")
    if isinstance(strings_ref, plistlib.UID):
        strings_obj = objects[strings_ref.data]
        result["strings"] = resolve_array(objects, strings_obj)
    else:
        result["strings"] = []

    di_ref = root.get("deviceInfo")
    if isinstance(di_ref, plistlib.UID):
        di = objects[di_ref.data]
        if isinstance(di, dict):
            result["device"] = {}
            for key in ("name", "version", "metalVersion", "build", "platform"):
                val = di.get(key)
                if isinstance(val, plistlib.UID):
                    result["device"][key] = resolve_string(
                        objects, objects[val.data]
                    )
                elif val is not None:
                    result["device"][key] = val

    result["encoder_info_size"] = root.get("encoderInfoSize", 40)
    result["gpu_command_info_size"] = root.get("gpuCommandInfoSize", 32)
    result["pipeline_state_info_size"] = root.get("pipelineStateInfoSize", 40)
    result["function_info_size"] = root.get("functionInfoSize", 48)
    result["command_buffer_info_size"] = root.get("commandBufferInfoSize", 32)

    result["encoders"] = _parse_encoder_info(objects, root)
    result["gpu_commands"] = _parse_gpu_command_info(objects, root)
    result["pipelines"] = _parse_pipeline_info(objects, root)
    result["functions"] = _parse_function_info(objects, root)

    sp_ref = root.get("shaderProfilerData")
    if isinstance(sp_ref, plistlib.UID):
        sp_obj = objects[sp_ref.data]
        sp_items = resolve_array(objects, sp_obj)
        result["shader_profiler"] = _parse_shader_profiler_data(
            objects, sp_items
        )
    else:
        result["shader_profiler"] = {}

    tl_ref = root.get("gpuTimelineData")
    if isinstance(tl_ref, plistlib.UID):
        tl_obj = objects[tl_ref.data]
        tl_items = resolve_array(objects, tl_obj)
        result["timeline"] = _parse_timeline_data(objects, tl_items)
    else:
        result["timeline"] = {}

    return result


def _get_nsdata(objects, root, key):
    """Extract raw bytes from an NSData-wrapped field."""
    ref = root.get(key)
    if isinstance(ref, plistlib.UID):
        obj = objects[ref.data]
        if isinstance(obj, dict) and "NS.data" in obj:
            return obj["NS.data"]
        if isinstance(obj, bytes):
            return obj
    return b""


def _parse_encoder_info(objects, root):
    """Parse encoderInfoData (40-byte entries).

    Layout (10 x u32):
      [0] object_id, [1] pad, [2-3] ptr (u64), [4] draw_call_count,
      [5] pad, [6] encoder_index, [7] pipeline_ref_count,
      [8] function_count, [9] type (1=render, 2=blit/compute)
    """
    data = _get_nsdata(objects, root, "encoderInfoData")
    entry_size = root.get("encoderInfoSize", 40)
    if not data or entry_size == 0:
        return []
    entries = []
    for i in range(len(data) // entry_size):
        chunk = data[i * entry_size : (i + 1) * entry_size]
        if len(chunk) < 40:
            continue
        num_u32 = entry_size // 4
        vals32 = struct.unpack_from(f"<{'I' * num_u32}", chunk)
        entries.append({
            "object_id": vals32[0],
            "draw_call_count": vals32[4],
            "encoder_index": vals32[6],
            "function_count": vals32[8],
            "type_hint": vals32[9],  # 1=render, 2=blit/compute
        })
    return entries


def _parse_gpu_command_info(objects, root):
    """Parse gpuCommandInfoData (32-byte entries)."""
    data = _get_nsdata(objects, root, "gpuCommandInfoData")
    entry_size = root.get("gpuCommandInfoSize", 32)
    if not data or entry_size == 0:
        return []
    entries = []
    for i in range(len(data) // entry_size):
        chunk = data[i * entry_size : (i + 1) * entry_size]
        if len(chunk) < 32:
            continue
        vals = struct.unpack_from("<IIIIIIII", chunk)
        entries.append({
            "index": vals[0],
            "encoder_index": vals[1],
            "function_count": vals[2],
            "pipeline_index": vals[3],
            "command_count": vals[4],
            "type": vals[6],
        })
    return entries


def _parse_pipeline_info(objects, root):
    """Parse pipelineStateInfoData (40-byte entries).

    Layout (10 x u32):
      [0] object_id, [1] pad, [2-3] ptr (u64), [4] unknown,
      [5] pad, [6] vertex_func_index, [7] fragment_func_index,
      [8] pad, [9] num_functions
    """
    data = _get_nsdata(objects, root, "pipelineStateInfoData")
    entry_size = root.get("pipelineStateInfoSize", 40)
    if not data or entry_size == 0:
        return []
    entries = []
    for i in range(len(data) // entry_size):
        chunk = data[i * entry_size : (i + 1) * entry_size]
        if len(chunk) < entry_size:
            continue
        vals = struct.unpack_from(f"<{'I' * (entry_size // 4)}", chunk)
        entries.append({
            "object_id": vals[0],
            "vertex_func_index": vals[6],
            "fragment_func_index": vals[7],
            "num_functions": vals[9],
        })
    return entries


def _parse_function_info(objects, root):
    """Parse functionInfoData (48-byte entries).

    Layout (12 x u32):
      [0] object_id, [1] pad, [2-3] ptr (u64), [4] unknown,
      [5] pad, [6] shader_type (0=vertex, 1=fragment),
      [7] string_index (into strings array), [8] pipeline_func_type,
      [9] pipeline_func_index, [10] pad, [11] pad
    """
    data = _get_nsdata(objects, root, "functionInfoData")
    entry_size = root.get("functionInfoSize", 48)
    if not data or entry_size == 0:
        return []
    entries = []
    for i in range(len(data) // entry_size):
        chunk = data[i * entry_size : (i + 1) * entry_size]
        if len(chunk) < entry_size:
            continue
        vals = struct.unpack_from(f"<{'I' * (entry_size // 4)}", chunk)
        entries.append({
            "object_id": vals[0],
            "shader_type": vals[6],  # 0=vertex, 1=fragment
            "string_index": vals[7],  # index into strings array
            "pipeline_func_type": vals[8],
            "pipeline_func_index": vals[9],
        })
    return entries


# ---------------------------------------------------------------------------
# Shader profiler data (nested plists)
# ---------------------------------------------------------------------------

def _parse_shader_profiler_data(outer_objects, sp_items):
    """Parse the shaderProfilerData array of nested plists."""
    result = {
        "counter_config": {},
        "gpu_config": {},
        "counter_defs": {},
        "frame_markers": [],
        "command_buffer_timestamps": [],
        "gprwcntr_entries": 0,
    }

    for idx, item in enumerate(sp_items):
        if isinstance(item, plistlib.UID):
            item = outer_objects[item.data]
        if not isinstance(item, dict):
            continue
        nested_data = item.get("NS.data", b"")
        if not nested_data:
            continue
        try:
            nobjs, nroot = load_keyed_archiver(nested_data)
        except Exception:
            continue
        if nroot is None:
            continue

        kv = keyed_root_dict(nobjs, nroot)
        if not kv:
            continue

        if "DerivedCounterConfigurationVariables" in kv and not result["gpu_config"]:
            _parse_counter_config(nobjs, kv, result)
        elif "Post Processing Frame Marker" in kv:
            marker = kv.get("Post Processing Frame Marker", 0)
            result["frame_markers"].append(marker)
        elif "Command Buffer Timestamps" in kv:
            _parse_cb_timestamps(nobjs, kv, result)
        elif "Num Encoders" in kv and "Frame Time Data" in kv:
            _parse_frame_time_entry(nobjs, kv, result)
        elif "ShaderProfilerData" in kv:
            result["gprwcntr_entries"] += 1

    return result


def _parse_counter_config(nobjs, kv, result):
    """Extract GPU config and counter definitions."""
    dccv = kv.get("DerivedCounterConfigurationVariables")
    if isinstance(dccv, dict):
        cfg = resolve_dict(nobjs, dccv)
        if isinstance(cfg, dict):
            result["gpu_config"] = {
                k: v for k, v in cfg.items()
                if isinstance(v, (int, float, str))
            }

    dcd = kv.get("DerivedCounterDictionary")
    if isinstance(dcd, dict):
        dcd_resolved = resolve_dict(nobjs, dcd)
        if isinstance(dcd_resolved, dict):
            dc = dcd_resolved.get("DerivedCounters")
            if isinstance(dc, dict):
                dc_resolved = resolve_dict(nobjs, dc)
                if isinstance(dc_resolved, dict):
                    _extract_counter_defs(nobjs, dc_resolved, result)


def _extract_counter_defs(nobjs, dc_resolved, result):
    """Extract limiter counter definitions."""
    for name, val in dc_resolved.items():
        ctr = resolve_dict(nobjs, val) if isinstance(val, dict) else val
        if not isinstance(ctr, dict):
            continue
        ctr_name = ctr.get("name", name)
        if isinstance(ctr_name, plistlib.UID):
            ctr_name = resolve_uid(nobjs, ctr_name)
        ctr_desc = ctr.get("description", "")
        if isinstance(ctr_desc, plistlib.UID):
            ctr_desc = resolve_uid(nobjs, ctr_desc)
        ctr_type = ctr.get("type", "")
        if isinstance(ctr_type, plistlib.UID):
            ctr_type = resolve_uid(nobjs, ctr_type)
        counters = ctr.get("counters", [])
        if isinstance(counters, dict) and "NS.objects" in counters:
            counters = [resolve_uid(nobjs, c) for c in counters["NS.objects"]]
        result["counter_defs"][str(name)] = {
            "name": str(ctr_name),
            "description": str(ctr_desc)[:200],
            "type": str(ctr_type),
            "counter_hashes": [str(c) for c in counters] if isinstance(counters, list) else [],
        }


def _parse_cb_timestamps(nobjs, kv, result):
    """Parse Command Buffer Timestamps from summary entry."""
    cbt = kv.get("Command Buffer Timestamps")
    if not isinstance(cbt, bytes) or len(cbt) < 16:
        return
    u64s = struct.unpack(f"<{len(cbt) // 8}Q", cbt)
    pairs = []
    for i in range(0, len(u64s) - 1, 2):
        pairs.append((u64s[i], u64s[i + 1]))
    result["command_buffer_timestamps"] = pairs

    fcpi = kv.get("Frame Consistent Perf Info")
    if isinstance(fcpi, dict):
        resolved = resolve_dict(nobjs, fcpi)
        if isinstance(resolved, dict):
            result["perf_state"] = {
                k: v for k, v in resolved.items()
                if isinstance(v, (int, float, str, bool))
            }


def _parse_frame_time_entry(nobjs, kv, result):
    """Parse the frame time summary entry."""
    result["num_encoders"] = kv.get("Num Encoders", 0)
    result["num_ring_buffers"] = kv.get("Num Ring Buffers", 0)
    result["num_frame_iterations"] = kv.get("Num Frame Iterations", 0)


# ---------------------------------------------------------------------------
# GPU timeline data (nested plists)
# ---------------------------------------------------------------------------

def _parse_timeline_data(outer_objects, tl_items):
    """Parse gpuTimelineData entries."""
    result = {
        "counter_config": {},
        "summary": {},
        "gprwcntr_sources": [],
    }

    for idx, item in enumerate(tl_items):
        if isinstance(item, plistlib.UID):
            item = outer_objects[item.data]
        if not isinstance(item, dict):
            continue
        nested_data = item.get("NS.data", b"")
        if not nested_data:
            continue
        try:
            nobjs, nroot = load_keyed_archiver(nested_data)
        except Exception:
            continue
        if nroot is None:
            continue

        kv = keyed_root_dict(nobjs, nroot)
        if not kv:
            continue

        if "DerivedCounterConfigurationVariables" in kv and "limiter sample counters" in kv:
            _parse_timeline_counter_config(nobjs, kv, result)
        elif "Derived Counter Sample Data" in kv:
            _parse_timeline_summary(nobjs, kv, result)
        elif "ShaderProfilerData" in kv:
            source = kv.get("Source", "")
            source_idx = kv.get("SourceIndex", 0)
            ring_idx = kv.get("RingBufferIndex", 0)
            spd = kv.get("ShaderProfilerData", b"")
            spd_size = len(spd) if isinstance(spd, bytes) else 0
            result["gprwcntr_sources"].append({
                "source": str(source),
                "source_index": source_idx,
                "ring_buffer_index": ring_idx,
                "data_size": spd_size,
            })

    return result


def _parse_timeline_counter_config(nobjs, kv, result):
    """Parse the timeline counter configuration entry."""
    lsc = kv.get("limiter sample counters")
    if isinstance(lsc, dict) and "NS.objects" in lsc:
        items = resolve_array(nobjs, lsc)
        result["limiter_counters"] = [str(c) for c in items]

    pc = kv.get("profileCounters")
    if isinstance(pc, dict) and "NS.objects" in pc:
        items = resolve_array(nobjs, pc)
        result["profile_counters"] = [str(c) for c in items]

    dccv = kv.get("DerivedCounterConfigurationVariables")
    if isinstance(dccv, dict):
        cfg = resolve_dict(nobjs, dccv)
        if isinstance(cfg, dict):
            result["counter_config"] = {
                k: v for k, v in cfg.items()
                if isinstance(v, (int, float, str))
            }


def _parse_timeline_summary(nobjs, kv, result):
    """Parse the timeline summary with encoder info and timing."""
    result["summary"]["num_encoders"] = kv.get("Num Encoders", 0)
    result["summary"]["fragment_counter"] = str(
        kv.get("Fragment Counter", "")
    )

    tb = kv.get("Timebase")
    if isinstance(tb, dict) and "NS.objects" in tb:
        tb_items = resolve_array(nobjs, tb)
        if len(tb_items) >= 2:
            result["summary"]["timebase_numer"] = tb_items[0]
            result["summary"]["timebase_denom"] = tb_items[1]

    eti = kv.get("Encoder Tile Info")
    if isinstance(eti, bytes) and len(eti) >= 16:
        vals = struct.unpack("<IIII", eti[:16])
        result["summary"]["tile_origin_x"] = vals[0]
        result["summary"]["tile_origin_y"] = vals[1]
        result["summary"]["tile_width"] = vals[2]
        result["summary"]["tile_height"] = vals[3]

    esid = kv.get("Encoder Sample Index Data")
    if isinstance(esid, bytes) and len(esid) >= 16:
        record_size = 16
        num_records = len(esid) // record_size
        enc_samples = []
        for i in range(num_records):
            chunk = esid[i * record_size : (i + 1) * record_size]
            vals = struct.unpack("<IIII", chunk)
            enc_samples.append({
                "start_index": vals[0],
                "type_count": vals[1],
                "sample_count": vals[2],
            })
        result["summary"]["encoder_samples"] = enc_samples

    pi = kv.get("Perf Info")
    if isinstance(pi, dict):
        pi_resolved = resolve_dict(nobjs, pi)
        if isinstance(pi_resolved, dict):
            result["summary"]["perf_info"] = {
                k: v for k, v in pi_resolved.items()
                if isinstance(v, (int, float, str))
            }

    dcid = kv.get("Derived Counters Info Data")
    if isinstance(dcid, dict):
        dcid_r = resolve_dict(nobjs, dcid)
        if isinstance(dcid_r, dict):
            dccv = dcid_r.get("DerivedCounterConfigurationVariables")
            if isinstance(dccv, dict):
                cfg = resolve_dict(nobjs, dccv)
                if isinstance(cfg, dict):
                    result["summary"]["gpu_config"] = {
                        k: v for k, v in cfg.items()
                        if isinstance(v, (int, float, str))
                    }

    dcsd = kv.get("Derived Counter Sample Data")
    if isinstance(dcsd, dict) and "NS.objects" in dcsd:
        items = resolve_array(nobjs, dcsd)
        enc_summaries = []
        for i, item in enumerate(items):
            arr = resolve_array(nobjs, item) if isinstance(item, dict) else []
            if len(arr) < 3:
                continue
            slot_sizes = []
            for slot in arr:
                inner = resolve_array(nobjs, slot) if isinstance(slot, dict) else []
                total = sum(
                    len(b) for b in inner if isinstance(b, bytes)
                )
                slot_sizes.append(total)
            enc_summaries.append({
                "encoder_index": i,
                "slot_sizes": slot_sizes,
            })
        result["summary"]["counter_sample_groups"] = enc_summaries

    ei = kv.get("Encoder Infos")
    if isinstance(ei, dict) and "NS.objects" in ei:
        enc_items = resolve_array(nobjs, ei)
        enc_infos = []
        for item in enc_items:
            if isinstance(item, bytes) and len(item) >= 16:
                vals = struct.unpack(f"<{len(item) // 4}I", item)
                enc_infos.append(list(vals))
        result["summary"]["encoder_infos"] = enc_infos


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def format_bytes(n):
    """Format byte count for display."""
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def print_summary(gputrace_dir):
    """Main entry point: parse everything and print the summary."""
    metadata = parse_metadata(gputrace_dir)
    expert = parse_expert_config(gputrace_dir)
    profiler = parse_gpuprofiler_raw(gputrace_dir)

    if not profiler:
        print("ERROR: Could not parse gpuprofiler_raw data.")
        return

    app_name = (
        profiler.get("trace_name", "")
        or metadata.get("app_title", "")
        or os.path.basename(gputrace_dir)
    )
    display_name = app_name
    if display_name.endswith(".gputrace"):
        display_name = display_name[: -len(".gputrace")]

    print()
    print(f"=== GPU Trace: {display_name} ===")

    device = profiler.get("device", {})
    device_name = device.get("name", expert.get("device_name", "Unknown"))
    metal_ver = device.get("metalVersion", expert.get("metal_version", "?"))
    os_ver = device.get("version", expert.get("os_version", "?"))
    build = device.get("build", expert.get("build", ""))

    gpu_config = (
        profiler.get("shader_profiler", {}).get("gpu_config", {})
        or profiler.get("timeline", {}).get("counter_config", {})
        or profiler.get("timeline", {}).get("summary", {}).get("gpu_config", {})
    )
    num_cores = gpu_config.get("num_cores", "?")
    num_frags = gpu_config.get("num_frags", "?")

    gpu_codename_map = {
        "Titan": "M1",
        "Ellis": "M1 Pro",
        "Jade": "M1 Max",
        "Rhodes": "M1 Ultra",
        "Staten": "M2",
        "Lobos": "M2 Pro",
        "Bali": "M2 Max",
        "Palma": "M2 Ultra",
        "Ibiza": "M3",
        "Vail": "M3 Pro",
        "Coll": "M3 Max",
        "Fuji": "M3 Ultra",
        "Donan": "M4",
        "Brava": "M4 Pro",
        "Tahoe": "M4 Max",
    }

    chip_name = gpu_codename_map.get(device_name, "")
    if chip_name:
        full_device = f"{chip_name} ({device_name})"
    else:
        full_device = device_name

    print(
        f"Device: Apple {full_device}"
        f", {num_cores} cores, {num_frags} fragment units"
    )
    print(f"Metal: {metal_ver}, macOS {os_ver}" + (f" ({build})" if build else ""))

    timestamp = profiler.get("unix_timestamp", 0)
    if timestamp:
        dt = datetime.datetime.fromtimestamp(timestamp)
        print(f"Captured: {dt.strftime('%Y-%m-%d %H:%M:%S')}")

    print()
    print("=== Frame Timing ===")

    cb_ts = profiler.get("shader_profiler", {}).get(
        "command_buffer_timestamps", []
    )
    summary = profiler.get("timeline", {}).get("summary", {})
    tb_numer = summary.get("timebase_numer", 125)
    tb_denom = summary.get("timebase_denom", 3)

    gpu_time_ms = None
    cb_durations = []
    if cb_ts:
        for i, (s, e) in enumerate(cb_ts):
            dur_ms = (e - s) * tb_numer / tb_denom / 1_000_000
            cb_durations.append((i, dur_ms))

        all_starts = [s for s, _ in cb_ts]
        all_ends = [e for _, e in cb_ts]
        total_ticks = max(all_ends) - min(all_starts)
        gpu_time_ms = total_ticks * tb_numer / tb_denom / 1_000_000
        print(f"GPU Time: {gpu_time_ms:.2f} ms (from command buffer timestamps)")

        significant = [(i, d) for i, d in cb_durations if d > 0.01]
        if len(significant) > 1 or (significant and abs(significant[0][1] - gpu_time_ms) > 0.1):
            for i, dur in significant:
                print(f"  Command buffer {i}: {dur:.2f} ms")

    target_fps = expert.get("target_fps")
    fps = expert.get("fps")
    cpu_time_ns = expert.get("cpu_time_ns")
    gpu_time_expert_ns = expert.get("gpu_time_ns")

    if target_fps:
        print(f"Target FPS: {target_fps:.0f}")
    if fps:
        print(f"Measured FPS: {fps:.1f}")
    if cpu_time_ns and isinstance(cpu_time_ns, (int, float)):
        print(f"CPU Time: {cpu_time_ns / 1_000_000:.2f} ms")
    if gpu_time_expert_ns and isinstance(gpu_time_expert_ns, (int, float)):
        print(f"GPU Time (expert): {gpu_time_expert_ns / 1_000_000:.2f} ms")

    if gpu_time_ms and gpu_time_ms > 0:
        effective_fps = 1000.0 / gpu_time_ms
        print(f"Effective FPS (from GPU): ~{effective_fps:.1f}")

    print()
    print("=== Render Passes ===")

    strings = profiler.get("strings", [])
    encoders = profiler.get("encoders", [])
    pipelines = profiler.get("pipelines", [])
    functions = profiler.get("functions", [])

    encoder_types = {1: "Render", 2: "Blit/Compute"}

    func_lookup = {}
    for fi, fn in enumerate(functions):
        si = fn.get("string_index", -1)
        stype = fn.get("shader_type", -1)  # 0=vertex, 1=fragment
        name = strings[si] if 0 <= si < len(strings) else f"func_{fi}"
        func_lookup[fi] = (stype, name)

    enc_durations = {}
    if len(cb_durations) == len(encoders):
        for (cb_i, dur), enc in zip(cb_durations, encoders):
            enc_durations[enc.get("encoder_index", cb_i)] = dur

    for i, enc in enumerate(encoders):
        enc_type = encoder_types.get(enc.get("type_hint", -1), "Unknown")
        draw_count = enc.get("draw_call_count", 0)
        dur = enc_durations.get(i)
        dur_str = f" ({dur:.2f} ms)" if dur and dur > 0.01 else ""

        if enc.get("type_hint") == 1:
            print(f"  Encoder {i} ({enc_type}): {draw_count} draw calls{dur_str}")
        elif draw_count:
            print(f"  Encoder {i} ({enc_type}): {draw_count} commands{dur_str}")
        else:
            print(f"  Encoder {i} ({enc_type}){dur_str}")

    if pipelines:
        for i, pip in enumerate(pipelines):
            vf_idx = pip.get("vertex_func_index", 0xFFFFFFFF)
            ff_idx = pip.get("fragment_func_index", 0xFFFFFFFF)
            vs_name = func_lookup.get(vf_idx, (-1, "?"))[1] if vf_idx != 0xFFFFFFFF else "none"
            fs_name = func_lookup.get(ff_idx, (-1, "?"))[1] if ff_idx != 0xFFFFFFFF else "none"
            print(f"  Pipeline {i}: {vs_name} / {fs_name}")

    tw = summary.get("tile_width", 0)
    th = summary.get("tile_height", 0)
    if tw and th:
        print(f"  Tile size: {tw}x{th}")

    if strings:
        print(f"  Shader functions: {', '.join(str(s) for s in strings)}")

    print()
    print("=== Performance Limiters ===")

    counter_defs = profiler.get("shader_profiler", {}).get("counter_defs", {})

    limiters = {}
    for key, cdef in counter_defs.items():
        name = cdef.get("name", key)
        ctype = cdef.get("type", "")
        desc = cdef.get("description", "")
        if ctype == "Percentage" and "Limiter" in name:
            limiters[key] = {
                "name": name,
                "description": desc,
            }

    if limiters:
        max_name_len = max(len(v["name"]) for v in limiters.values())
        max_name_len = min(max_name_len, 45)  # cap alignment width

        for key in sorted(limiters, key=lambda k: limiters[k]["name"]):
            lim = limiters[key]
            name = lim["name"]
            desc = lim["description"]
            if desc and desc != name and "%" not in desc[:3]:
                short_desc = desc.split(".")[0][:70]
            else:
                short_desc = ""
            padded = name.ljust(max_name_len)
            if short_desc:
                print(f"  {padded}  {short_desc}")
            else:
                print(f"  {name}")

        print()
        print("  (Limiter percentages are computed by Xcode from raw GPRWCNTR")
        print("   per-tile samples using a proprietary expression language.)")
        print("  Use Xcode's Performance tab to see actual values.")
    else:
        print("  No limiter counter definitions found.")

    print()
    print("=== GPU Config ===")
    if gpu_config:
        display_names = {
            "gpu_gen": "GPU Generation",
            "num_cores": "Shader Cores",
            "num_frags": "Fragment Units",
            "num_gps": "GPU Groups (GPs)",
            "num_mgpus": "Multi-GPU Count",
            "usc_gen": "USC Generation",
            "gpu_var": "GPU Variant",
            "is_sksm": "Shared Memory",
        }
        for key in [
            "gpu_gen", "num_cores", "num_frags", "num_gps",
            "num_mgpus", "usc_gen", "gpu_var", "is_sksm",
        ]:
            if key in gpu_config:
                label = display_names.get(key, key)
                print(f"  {label}: {gpu_config[key]}")
        for key, val in sorted(gpu_config.items()):
            if key not in display_names:
                print(f"  {key}: {val}")
    else:
        print("  No GPU config found.")

    print()
    print("=== Raw Data ===")

    sp = profiler.get("shader_profiler", {})
    gprwcntr_count = sp.get("gprwcntr_entries", 0)
    frame_markers = sp.get("frame_markers", [])
    tl = profiler.get("timeline", {})
    gprwcntr_sources = tl.get("gprwcntr_sources", [])
    counter_groups = summary.get("counter_sample_groups", [])

    print(f"  GPRWCNTR blobs: {gprwcntr_count} (shader profiler) + {len(gprwcntr_sources)} (timeline)")
    if gprwcntr_sources:
        total_gprwcntr = sum(s["data_size"] for s in gprwcntr_sources)
        print(f"  Timeline counter data: {format_bytes(total_gprwcntr)}")
        by_source = {}
        for src in gprwcntr_sources:
            name = src["source"]
            by_source[name] = by_source.get(name, 0) + src["data_size"]
        for name, size in sorted(by_source.items()):
            count = sum(1 for s in gprwcntr_sources if s["source"] == name)
            print(f"    {name}: {count} blobs, {format_bytes(size)}")

    if counter_groups:
        total_sample_data = sum(sum(g["slot_sizes"]) for g in counter_groups)
        print(f"  Derived counter samples: {len(counter_groups)} groups, {format_bytes(total_sample_data)}")

    print(f"  Frame markers: {frame_markers}")
    print(f"  Counter definitions: {len(counter_defs)} limiter types")

    perf_state = sp.get("perf_state", {})
    if perf_state:
        consistent = perf_state.get("consistent", None)
        level = perf_state.get("level", None)
        parts = []
        if consistent is not None:
            parts.append(f"consistent={consistent}")
        if level is not None:
            parts.append(f"level={level}")
        if parts:
            print(f"  Performance state: {', '.join(parts)}")

    store_path = os.path.join(gputrace_dir, "store0")
    if os.path.exists(store_path):
        try:
            with open(store_path, "rb") as f:
                store_raw = f.read()
            store_data = zlib.decompress(store_raw)
            if len(store_data) >= 16:
                # Try both uniform buffer layouts:
                # Params (standard shader): viewport at offset 32 (after two Range structs)
                # PerturbationParams: viewport at offset 0
                viewport_w = viewport_h = 0
                vals = struct.unpack_from(f"<{min(len(store_data)//4, 16)}f", store_data)
                if len(vals) >= 10 and vals[8] > 100 and vals[9] > 100:
                    # Standard Params layout: viewport at [8],[9]
                    viewport_w, viewport_h = vals[8], vals[9]
                elif len(vals) >= 2 and vals[0] > 100 and vals[1] > 100:
                    # PerturbationParams layout: viewport at [0],[1]
                    viewport_w, viewport_h = vals[0], vals[1]
                if viewport_w > 0 and viewport_h > 0:
                    w, h = int(viewport_w), int(viewport_h)
                    print(f"  Render resolution: {w}x{h} (from GPU uniform buffer)")
                    if w > 1920 or h > 1080:
                        print(f"  *** Retina detected: {w*h:,} pixels ***")
        except Exception as e:
            print(f"  (Could not parse store0: {e})")

    preview_path = os.path.join(gputrace_dir, "(gpu.quicklook-preview)")
    if os.path.exists(preview_path):
        size = os.path.getsize(preview_path)
        print(f"  Frame preview: {format_bytes(size)} (zlib-compressed PNG)")

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path/to/app.gputrace>")
        sys.exit(1)

    gputrace_dir = sys.argv[1]

    if not os.path.isdir(gputrace_dir):
        print(f"ERROR: {gputrace_dir} is not a directory")
        sys.exit(1)

    print_summary(gputrace_dir)


if __name__ == "__main__":
    main()
