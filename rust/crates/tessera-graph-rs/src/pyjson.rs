//! Python's `json.dumps` text, `repr(float)`, `format(x, 'g')` and `shlex.quote`.

use serde_json::Value;

/// `json.dumps(text)`: ASCII only, as Python's default `ensure_ascii` writes it.
pub fn string(text: &str) -> String {
    let mut out = String::from('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `repr(float)`.
pub fn float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    let exp_form = format!("{value:e}");
    let (mantissa, exponent) = exp_form.split_once('e').unwrap_or((&exp_form, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let sign = if negative { "-" } else { "" };
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let body = if point <= 0 {
            format!("0.{}{}", "0".repeat((-point) as usize), digits)
        } else if point as usize >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(point as usize - digits.len()))
        } else {
            format!(
                "{}.{}",
                &digits[..point as usize],
                &digits[point as usize..]
            )
        };
        format!("{sign}{body}")
    } else {
        let tail = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        format!(
            "{sign}{tail}e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    }
}

/// `format(number, 'g')`.
pub fn general(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let exponent = format!("{value:.5e}");
    let (mantissa, power) = exponent.split_once('e').unwrap_or((&exponent, "0"));
    let power: i32 = power.parse().unwrap_or(0);
    let trim = |s: String| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if !(-4..6).contains(&power) {
        format!(
            "{}e{}{:02}",
            trim(mantissa.to_string()),
            if power < 0 { '-' } else { '+' },
            power.abs()
        )
    } else {
        trim(format!("{:.*}", (5 - power).max(0) as usize, value))
    }
}

pub fn number(value: &serde_json::Number) -> String {
    match value.as_f64() {
        Some(f) if !value.is_i64() && !value.is_u64() => float(f),
        _ => value.to_string(),
    }
}

/// `json.dumps(value, sort_keys=sort, separators=...)`.
pub fn dumps(value: &Value, sort: bool, compact: bool) -> String {
    let (item, key) = if compact { (",", ":") } else { (", ", ": ") };
    match value {
        Value::Null => "null".into(),
        Value::Bool(b) => if *b { "true" } else { "false" }.into(),
        Value::Number(n) => number(n),
        Value::String(s) => string(s),
        Value::Array(a) => format!(
            "[{}]",
            a.iter()
                .map(|v| dumps(v, sort, compact))
                .collect::<Vec<_>>()
                .join(item)
        ),
        Value::Object(o) => {
            let mut entries: Vec<(&String, &Value)> = o.iter().collect();
            if sort {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            format!(
                "{{{}}}",
                entries
                    .iter()
                    .map(|(k, v)| format!("{}{key}{}", string(k), dumps(v, sort, compact)))
                    .collect::<Vec<_>>()
                    .join(item)
            )
        }
    }
}

/// `shlex.quote`.
pub fn shell_quote(text: &str) -> String {
    if text.is_empty() {
        return "''".into();
    }
    if text
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c))
    {
        return text.into();
    }
    format!("'{}'", text.replace('\'', "'\"'\"'"))
}

/// `repr(list_of_str)`.
pub fn repr_list(items: &[String]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| crate::scan::repr(s))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_like_python() {
        assert_eq!(float(40.0), "40.0");
        assert_eq!(float(0.1), "0.1");
        assert_eq!(float(1e16), "1e+16");
        assert_eq!(float(1.5e-5), "1.5e-05");
        assert_eq!(float(123456.789), "123456.789");
        assert_eq!(float(0.0001), "0.0001");
        assert_eq!(general(4200.0), "4200");
        assert_eq!(general(1234567.0), "1.23457e+06");
        assert_eq!(general(37.5), "37.5");
    }

    #[test]
    fn json_floats_round_trip_like_python() {
        let parsed: Value = serde_json::from_str("[0.9999999999999999, 1e-07, 123.456]").unwrap();
        assert_eq!(
            dumps(&parsed, false, false),
            "[0.9999999999999999, 1e-07, 123.456]"
        );
    }

    #[test]
    fn strings_escape_like_python() {
        assert_eq!(string("a\"é\u{1F600}"), "\"a\\\"\\u00e9\\ud83d\\ude00\"");
        assert_eq!(shell_quote("{\"a\":1}"), "'{\"a\":1}'");
        assert_eq!(shell_quote("a/b.py"), "a/b.py");
    }
}
