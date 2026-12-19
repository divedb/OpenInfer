//! A small deterministic JSON writer.
//!
//! The fixtures must be byte-identical on every regeneration, so the harness
//! never relies on a serializer's formatting choices. `J` keeps object keys in
//! insertion order, renders scalar arrays several per line, and represents
//! every `f32` as its bit pattern plus Rust's shortest representation.

use crate::util;

#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    Str(String),
    /// An `f32`, rendered as `{"bits": "0x…", "value": "<shortest repr>"}`.
    F32(f32),
    Arr(Vec<J>),
    /// Object with keys in insertion order.
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn str(s: impl Into<String>) -> Self {
        J::Str(s.into())
    }

    /// Ordered object from `(key, value)` pairs.
    pub fn obj(pairs: Vec<(&str, J)>) -> Self {
        J::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    pub fn empty_obj() -> Self {
        J::Obj(Vec::new())
    }

    pub fn opt(v: Option<J>) -> Self {
        v.unwrap_or(J::Null)
    }

    pub fn opt_u64(v: Option<u64>) -> Self {
        v.map(J::U64).unwrap_or(J::Null)
    }

    pub fn opt_str(v: Option<String>) -> Self {
        v.map(J::Str).unwrap_or(J::Null)
    }

    /// `words` as lowercase hex, `per_chunk` words per string.
    pub fn hex_u32_chunked(words: &[u32], per_chunk: usize) -> Self {
        J::Arr(
            words
                .chunks(per_chunk)
                .map(|chunk| J::Str(util::hex_u32s(chunk)))
                .collect(),
        )
    }

    /// `values` as lowercase hex, `per_chunk` values per string.
    pub fn hex_u64_chunked(values: &[u64], per_chunk: usize) -> Self {
        J::Arr(
            values
                .chunks(per_chunk)
                .map(|chunk| J::Str(util::hex_u64s(chunk)))
                .collect(),
        )
    }

    fn is_scalar(&self) -> bool {
        matches!(
            self,
            J::Null | J::Bool(_) | J::U64(_) | J::I64(_) | J::Str(_)
        )
    }

    fn scalar_text(&self) -> String {
        match self {
            J::Null => "null".to_string(),
            J::Bool(b) => b.to_string(),
            J::U64(v) => v.to_string(),
            J::I64(v) => v.to_string(),
            J::Str(s) => serde_json::to_string(s).expect("string escapes"),
            _ => unreachable!(),
        }
    }

    fn render(&self, out: &mut String, indent: usize) {
        match self {
            J::F32(v) => {
                out.push_str(&format!(
                    "{{\"bits\": \"0x{:08x}\", \"value\": {:?}}}",
                    v.to_bits(),
                    v
                ));
            }
            J::Obj(pairs) if pairs.is_empty() => out.push_str("{}"),
            J::Obj(pairs) => {
                out.push_str("{\n");
                for (i, (key, value)) in pairs.iter().enumerate() {
                    push_indent(out, indent + 1);
                    out.push_str(&serde_json::to_string(key).expect("string escapes"));
                    out.push_str(": ");
                    value.render(out, indent + 1);
                    if i + 1 != pairs.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push('}');
            }
            J::Arr(items) if items.is_empty() => out.push_str("[]"),
            J::Arr(items) if items.iter().all(J::is_scalar) => {
                // Scalar arrays wrap at `width` columns so a diff shows the
                // few changed values instead of one very long line.
                const WIDTH: usize = 96;
                out.push('[');
                let mut column = indent * 2 + 1;
                for (i, item) in items.iter().enumerate() {
                    let text = item.scalar_text();
                    let item_len = text.len() + usize::from(i != 0);
                    if i != 0 && column + item_len + 1 > WIDTH {
                        out.push('\n');
                        push_indent(out, indent + 1);
                        column = (indent + 1) * 2;
                    } else if i != 0 {
                        out.push(' ');
                        column += 1;
                    }
                    out.push_str(&text);
                    column += text.len();
                    if i + 1 != items.len() {
                        out.push(',');
                        column += 1;
                    }
                }
                out.push(']');
            }
            J::Arr(items) => {
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    push_indent(out, indent + 1);
                    item.render(out, indent + 1);
                    if i + 1 != items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push(']');
            }
            scalar => out.push_str(&scalar.scalar_text()),
        }
    }

    /// Pretty JSON followed by a newline.
    pub fn to_pretty(&self) -> String {
        let mut out = String::new();
        self.render(&mut out, 0);
        out.push('\n');
        out
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            J::U64(v) => Some(*v),
            _ => None,
        }
    }

    /// Number of records, for the manifest.
    pub fn is_null(&self) -> bool {
        matches!(self, J::Null)
    }

    pub fn len(&self) -> usize {
        match self {
            J::Arr(items) => items.len(),
            J::Obj(pairs) => pairs.len(),
            _ => 0,
        }
    }
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("  ");
    }
}

impl From<bool> for J {
    fn from(v: bool) -> Self {
        J::Bool(v)
    }
}
impl From<u16> for J {
    fn from(v: u16) -> Self {
        J::U64(v as u64)
    }
}
impl From<u32> for J {
    fn from(v: u32) -> Self {
        J::U64(v as u64)
    }
}
impl From<u64> for J {
    fn from(v: u64) -> Self {
        J::U64(v)
    }
}
impl From<usize> for J {
    fn from(v: usize) -> Self {
        J::U64(v as u64)
    }
}
impl From<String> for J {
    fn from(v: String) -> Self {
        J::Str(v)
    }
}
impl From<&str> for J {
    fn from(v: &str) -> Self {
        J::Str(v.to_string())
    }
}
impl From<&String> for J {
    fn from(v: &String) -> Self {
        J::Str(v.clone())
    }
}
impl<T: Into<J>> From<Vec<T>> for J {
    fn from(v: Vec<T>) -> Self {
        J::Arr(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<J>> From<Option<T>> for J {
    fn from(v: Option<T>) -> Self {
        v.map(Into::into).unwrap_or(J::Null)
    }
}

/// Builds a `J::Obj` from `key => value` pairs.
#[macro_export]
macro_rules! obj {
    ($($key:literal => $value:expr),* $(,)?) => {
        $crate::json::J::Obj(vec![$(($key.to_string(), $crate::json::J::from($value))),*])
    };
}

/// Builds a `J::Arr`.
#[macro_export]
macro_rules! arr {
    ($($value:expr),* $(,)?) => {
        $crate::json::J::Arr(vec![$($crate::json::J::from($value)),*])
    };
}
