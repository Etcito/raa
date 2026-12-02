//! Parity for uaa's WOFF2 transformed glyf/loca reconstruction.
//! Golden: `node scripts/parity/woff2_glyf.ts <file>` in the uaa repo.
use raa_ui_core::woff2_glyf::reconstruct_glyf_loca;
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
fn rust_woff2_glyf_matches_uaa() {
    let root: Value = serde_json::from_str(include_str!("golden/woff2_glyf.json")).unwrap();
    let cases = root["cases"].as_array().unwrap();
    assert!(cases.len() >= 17);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let input = hex_decode(case["transformed"].as_str().unwrap());
        let loca_len = case["locaOrigLength"].as_u64().unwrap() as u32;
        let result = reconstruct_glyf_loca(&input, loca_len);
        if case["ok"].as_bool().unwrap() {
            let got = result.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                got.glyf,
                hex_decode(case["glyf"].as_str().unwrap()),
                "{name}: glyf"
            );
            assert_eq!(
                got.loca,
                hex_decode(case["loca"].as_str().unwrap()),
                "{name}: loca"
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
