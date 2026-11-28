mod public_cli;

use std::ffi::OsString;
use std::process::ExitCode;

fn main() -> ExitCode {
    let argv: Vec<OsString> = std::env::args_os().collect();
    if argv.get(1).is_some_and(|name| name == "plugin-build") {
        let args: Result<Vec<_>, _> = argv
            .into_iter()
            .skip(2)
            .map(OsString::into_string)
            .collect();
        return match args {
            Ok(args) => ExitCode::from(omafaze::plugin_port::run_builder(&args) as u8),
            Err(_) => {
                eprintln!("omafaze: plugin builder arguments must be UTF-8");
                ExitCode::from(2)
            }
        };
    }
    public_cli::dispatch(&argv[1..]).unwrap_or(ExitCode::from(2))
}
