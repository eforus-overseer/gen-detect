use serde::{Deserialize, Serialize};

/// A box as fractions of image width/height, origin top-left (Jev's Box convention).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
}

impl Rect {
    pub fn full() -> Self {
        Rect {
            top: 0.0,
            bottom: 1.0,
            left: 0.0,
            right: 1.0,
        }
    }

    pub fn area(&self) -> f64 {
        (self.right - self.left).max(0.0) * (self.bottom - self.top).max(0.0)
    }

    pub fn iou(&self, other: &Rect) -> f64 {
        let inter = Rect {
            top: self.top.max(other.top),
            bottom: self.bottom.min(other.bottom),
            left: self.left.max(other.left),
            right: self.right.min(other.right),
        }
        .area();
        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }

    /// Re-express `self` (in the padded frame) relative to `content`, a sub-rect of
    /// that frame holding the original image. Clamped to [0, 1].
    pub fn relative_to(&self, content: &Rect) -> Rect {
        let w = content.right - content.left;
        let h = content.bottom - content.top;
        let c = |v: f64| v.clamp(0.0, 1.0);
        Rect {
            left: c((self.left - content.left) / w),
            right: c((self.right - content.left) / w),
            top: c((self.top - content.top) / h),
            bottom: c((self.bottom - content.top) / h),
        }
    }
}
