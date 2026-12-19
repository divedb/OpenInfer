//! Reference end-to-end test assets extracted from
//! `infire/infire-server/src/main.rs`: the golden prompts with their expected
//! responses, the penalty prompts and the needle-in-a-haystack requests. The
//! requests are rebuilt exactly as the reference tests build them.

use std::path::Path;

use crate::util::{HarnessError, Result, read_reference_text};

const MAIN_RS: &str = "infire-server/src/main.rs";
const HAYSTACK: &str = "infire-server/testdata/wizard of oz.txt";

pub struct GoldenRequest {
    pub name: String,
    /// The exact request body the reference test sends.
    pub request_json: String,
    /// `Some` for the tests with an exact expected response.
    pub expected_response: Option<String>,
    /// `true` when the reference asserts the response differs from `expected_response`.
    pub expect_difference: bool,
    /// Substrings the reference asserts to be present.
    pub expected_contains: Vec<String>,
    /// Name of the reference test.
    pub test: &'static str,
}

/// A raw string literal `r#"…"#` starting at `pos`; returns the content and
/// the position after the literal.
fn raw_string(src: &str, pos: usize) -> Option<(String, usize)> {
    let rest = &src[pos..];
    let hashes = rest[1..].chars().take_while(|c| *c == '#').count();
    let opener = format!("r{}\"", "#".repeat(hashes));
    if !rest.starts_with(&opener) {
        return None;
    }
    let start = pos + opener.len();
    let closer = format!("\"{}", "#".repeat(hashes));
    let end = start + src[start..].find(&closer)?;
    Some((src[start..end].to_string(), end + closer.len()))
}

/// A string literal starting at `pos`: raw (`r#"…"#`) or plain with escapes.
/// Returns the value and the position after the literal.
pub fn string_literal(src: &str, pos: usize) -> Option<(String, usize)> {
    if src[pos..].starts_with('r') {
        return raw_string(src, pos);
    }
    if !src[pos..].starts_with('"') {
        return None;
    }
    let mut value = String::new();
    let mut chars = src[pos + 1..].char_indices().peekable();
    while let Some((offset, c)) = chars.next() {
        match c {
            '"' => return Some((value, pos + 1 + offset + 1)),
            '\\' => match chars.next() {
                Some((_, 'n')) => value.push('\n'),
                Some((_, 't')) => value.push('\t'),
                Some((_, 'r')) => value.push('\r'),
                Some((_, '"')) => value.push('"'),
                Some((_, '\'')) => value.push('\''),
                Some((_, '\\')) => value.push('\\'),
                Some((_, '0')) => value.push('\0'),
                _ => return None,
            },
            c => value.push(c),
        }
    }
    None
}

/// Every string literal from `start` up to `end` in `src`, with the offset
/// at which each literal begins.
fn string_literals_in(src: &str, start: usize, end: usize) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut pos = start;
    while let Some(offset) = src[pos..end].find(['"', 'r']) {
        pos += offset;
        let is_raw = src[pos..].starts_with("r\"") || src[pos..].starts_with("r#\"");
        let is_plain = src[pos..].starts_with('"');
        if is_raw || is_plain {
            if let Some((text, next)) = string_literal(src, pos) {
                if next <= end {
                    out.push((text, pos));
                    pos = next;
                    continue;
                }
            }
        }
        pos += 1;
    }
    out
}

fn marker(src: &str, marker: &str) -> Result<usize> {
    src.find(marker)
        .ok_or_else(|| HarnessError(format!("{MAIN_RS}: marker {marker:?} missing")))
}

/// Every string literal between two markers of a source file.
pub fn string_literals_between(
    src: &str,
    start_marker: &str,
    end_marker: &str,
) -> Result<Vec<String>> {
    let start = marker(src, start_marker)?;
    let end = start + src[start..]
        .find(end_marker)
        .ok_or_else(|| HarnessError(format!("{MAIN_RS}: marker {end_marker:?} missing")))?;
    Ok(string_literals_in(src, start, end).into_iter().map(|(t, _)| t).collect())
}

/// Every string literal from a marker to the end of a source file.
pub fn string_literals_from(src: &str, start_marker: &str) -> Result<Vec<String>> {
    let start = marker(src, start_marker)?;
    Ok(string_literals_in(src, start, src.len()).into_iter().map(|(t, _)| t).collect())
}

/// Every string literal from a marker to the end of a source file, each with
/// the name of the enclosing `fn`.
pub fn string_literals_with_test_names(src: &str, start_marker: &str) -> Result<Vec<(String, String)>> {
    let start = marker(src, start_marker)?;
    Ok(string_literals_in(src, start, src.len())
        .into_iter()
        .map(|(text, at)| {
            let test = src[..at]
                .rfind("\n    fn ")
                .map(|p| p + "\n    fn ".len())
                .map(|p| src[p..].split(['(', ' ', '<']).next().unwrap_or("").to_string())
                .unwrap_or_default();
            (text, test)
        })
        .collect())
}

/// Replays `format!` on a format string that only uses `{{`, `}}` and one
/// named argument.
fn format_single(text: &str, name: &str, value: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            '{' => {
                let mut arg = String::new();
                for c in chars.by_ref() {
                    if c == '}' {
                        break;
                    }
                    arg.push(c);
                }
                if arg != name {
                    out.push_str(&format!("{{{arg}}}"));
                } else {
                    out.push_str(value);
                }
            }
            c => out.push(c),
        }
    }
    out
}

/// `escape_for_json` of the reference test.
pub fn escape_for_json(text: &str) -> String {
    let quoted = serde_json::to_string(text).unwrap();
    quoted[1..quoted.len() - 1].to_string()
}

/// `bury_needle` of the reference test: the first `line` lines and the
/// remaining lines are each concatenated without separators.
pub fn bury_needle(haystack: &str, needle: &str, line: usize) -> String {
    let mut lines = haystack.lines();
    let mut buried: String = (&mut lines).take(line).collect();
    buried += needle;
    buried.extend(lines);
    buried
}

pub fn golden_requests(reference: &Path) -> Result<Vec<GoldenRequest>> {
    let src = read_reference_text(reference, MAIN_RS)?;
    let haystack = read_reference_text(reference, HAYSTACK)?;

    let prompts = string_literals_between(
        &src,
        "const TEST_PROMPTS",
        "async fn send_prompt",
    )?;
    if prompts.len() != 8 {
        return Err(HarnessError(format!(
            "{MAIN_RS}: expected 4 prompt pairs in TEST_PROMPTS, found {} literals",
            prompts.len() / 2
        )));
    }
    let mut out = Vec::new();
    for (index, pair) in prompts.chunks(2).enumerate() {
        out.push(GoldenRequest {
            name: format!("golden_prompt_{}", index + 1),
            request_json: pair[0].clone(),
            expected_response: Some(pair[1].clone()),
            expect_difference: false,
            expected_contains: Vec::new(),
            test: "e2e_llama3_basic",
        });
    }

    let penalties: Vec<String> = string_literals_between(
        &src,
        "async fn e2e_llama3_penalties",
        "fn escape_for_json",
    )?
    .into_iter()
    .filter(|literal| literal.starts_with("{\"messages\""))
    .collect();
    if penalties.len() != 2 {
        return Err(HarnessError(format!(
            "{MAIN_RS}: expected 2 penalty prompts, found {}",
            penalties.len()
        )));
    }
    out.push(GoldenRequest {
        name: "penalties_seed_100".to_string(),
        request_json: penalties[0].clone(),
        expected_response: Some("leopard".repeat(10)),
        expect_difference: false,
        expected_contains: Vec::new(),
        test: "e2e_llama3_penalties",
    });
    out.push(GoldenRequest {
        name: "penalties_seed_100_frequency_penalty_10".to_string(),
        request_json: penalties[1].clone(),
        // The reference asserts this response differs from "leopard" x 10.
        expected_response: Some("leopard".repeat(10)),
        expect_difference: true,
        expected_contains: Vec::new(),
        test: "e2e_llama3_penalties",
    });

    let needle_start = src
        .find("async fn e2e_llama3_needle_in_haystack")
        .ok_or_else(|| HarnessError(format!("{MAIN_RS}: needle test missing")))?;
    let needle_test = &src[needle_start..];
    let needle_offset = needle_test
        .find("let needle = ")
        .ok_or_else(|| HarnessError(format!("{MAIN_RS}: needle literal missing")))?
        + "let needle = ".len();
    let needle = string_literal(&src, needle_start + needle_offset)
        .ok_or_else(|| HarnessError(format!("{MAIN_RS}: needle literal unparsable")))?
        .0;
    let template_pos = needle_start
        + needle_test
            .find("r#\"{{\"messages\":")
            .ok_or_else(|| HarnessError(format!("{MAIN_RS}: needle request template missing")))?;
    let (template, _) = string_literal(&src, template_pos)
        .ok_or_else(|| HarnessError(format!("{MAIN_RS}: needle request template unparsable")))?;
    for line in [0usize, 2000, 4000] {
        let buried = escape_for_json(&bury_needle(&haystack, &needle, line));
        out.push(GoldenRequest {
            name: format!("needle_in_haystack_line_{line}"),
            request_json: format_single(&template, "haystack_w_needle", &buried),
            expected_response: None,
            expect_difference: false,
            expected_contains: vec!["314".to_string(), "Ivan".to_string()],
            test: "e2e_llama3_needle_in_haystack",
        });
    }

    // Every request must be the JSON the reference test claims it is.
    for request in &out {
        serde_json::from_str::<serde_json::Value>(&request.request_json).map_err(|err| {
            HarnessError(format!("request {} is not valid JSON: {err}", request.name))
        })?;
    }
    Ok(out)
}
