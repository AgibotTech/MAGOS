"""Follow task waits, check or measure worker queues, and record experiments."""
import argparse

from . import log, schedule, trace


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent", description=__doc__)
    commands = parser.add_subparsers(required=True, title="commands")
    for module in (trace, schedule, log):
        name = module.__name__.split(".")[-1]
        command = commands.add_parser(name, help=module.__doc__, description=module.__doc__)
        module.arguments(command)
        command.set_defaults(run=module.run)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
