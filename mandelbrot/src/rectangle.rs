use serde::Serialize;

use super::vector::Vector;

#[derive(Debug, Clone, Serialize)]
pub struct Rectangle {
    pub start: Vector,
    pub end: Vector,
}

impl Rectangle {
    pub fn new(start: Vector, end: Vector) -> Self {
        Rectangle { start, end }
    }
}
