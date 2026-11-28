//! The direct, read-only cases are runnable with Cargo alone. Cases with
//! system paths or sockets must use the external namespace replay wrapper.
use std::process::Command;

#[test]
fn standalone_parses_the_original_direct_cases() {
    for (args, code, stdout, stderr) in [
        (
            &["--help"][..],
            0,
            include_bytes!("fixtures/cli-help.stdout").as_slice(),
            include_bytes!("fixtures/cli-help.stderr").as_slice(),
        ),
        (
            &["not-an-omafaze-command"][..],
            2,
            include_bytes!("fixtures/cli-unknown.stdout").as_slice(),
            include_bytes!("fixtures/cli-unknown.stderr").as_slice(),
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_omafaze"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(code));
        assert_eq!(output.stdout, stdout, "{args:?}");
        assert_eq!(output.stderr, stderr, "{args:?}");
    }

    let bad_list = Command::new(env!("CARGO_BIN_EXE_omafaze"))
        .args(["list", "--bogus"])
        .output()
        .unwrap();
    assert_eq!(bad_list.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&bad_list.stderr),
        "omafaze: usage: omafaze list [--json]\n"
    );
}
