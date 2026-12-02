//! Parity for uaa's WOFF2 decoder against the real TypeScript implementation.
//! Golden: `node scripts/parity/woff2.ts <file>` in the uaa repo.
use raa_ui_core::woff2::decode_woff2;
use serde_json::Value;

fn hex_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let h = |c: u8| -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("bad hex"),
        }
    };
    let mut out = Vec::with_capacity(b.len() / 2);
    for i in (0..b.len()).step_by(2) {
        out.push((h(b[i]) << 4) | h(b[i + 1]));
    }
    out
}

#[test]
fn rust_woff2_matches_uaa() {
    let root: Value = serde_json::from_str(include_str!("golden/woff2.json")).unwrap();
    let cases = root["cases"].as_array().unwrap();
    assert!(cases.len() >= 30);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let input = hex_decode(case["input"].as_str().unwrap());
        let stream = case["stream"].as_str().map(hex_decode);
        let decompress_error = case["decompressError"].as_str().map(str::to_string);
        let decompress = |_b: &[u8]| -> Result<Vec<u8>, String> {
            if let Some(e) = &decompress_error {
                Err(e.clone())
            } else if let Some(s) = &stream {
                Ok(s.clone())
            } else {
                Err("unexpected decompressor call".to_string())
            }
        };
        let result = decode_woff2(&input, &decompress);
        if case["ok"].as_bool().unwrap() {
            let got = result.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                got,
                hex_decode(case["sfnt"].as_str().unwrap()),
                "{name}: sfnt"
            );
        } else {
            let err = match result {
                Ok(_) => panic!("{name}: expected error"),
                Err(e) => e,
            };
            assert_eq!(
                err.code.as_str(),
                case["code"].as_str().unwrap(),
                "{name}: code"
            );
            assert_eq!(err.path, case["path"].as_str().unwrap(), "{name}: path");
            assert_eq!(
                err.message,
                case["message"].as_str().unwrap(),
                "{name}: message"
            );
        }
    }
}
