//! The command-line interface of `DualCube` (`parser`: the commands and their flags, `commands`: running them). A
//! library next to `main.rs`, so that the workspace tests (`crates/dualcube-tests`) can run commands in-process.

mod commands;
mod parser;

use clap::{CommandFactory, Parser};

/// Runs the command line `argv` (the first element is the program name). Without a command, prints the help.
pub fn cli_main(argv: Vec<String>) -> anyhow::Result<()> {
    let cli = match parser::Cli::try_parse_from(argv) {
        Ok(cli) => cli,
        Err(error) if !error.use_stderr() => {
            error.print()?;
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    match cli.command {
        Some(command) => commands::run(command),
        None => Ok(parser::Cli::command().print_help()?),
    }
}
