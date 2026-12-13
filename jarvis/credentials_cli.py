"""jarvis credentials: store API keys encrypted for this Windows account."""

import getpass
import sys

from .config import JarvisError
from .credentials import SERVICES, seal


def register(commands):
    credentials = commands.add_parser("credentials", help="Store API keys that only the credential process opens")
    credentials = credentials.add_subparsers(dest="action", required=True)
    credentials.add_parser("status", help="Show which keys are set and where, never their values")
    for name, text in (("set", "Type or pipe in a key and store it encrypted"),
                       ("import", "Store the key that Jarvis now reads from TOML or the environment"),
                       ("delete", "Delete a stored key")):
        credentials.add_parser(name, help=text).add_argument("service", choices=SERVICES)


def run(args, config):
    credentials = config.credentials
    if args.action == "status":
        return {service: credentials.source(service) or "not set" for service in SERVICES}
    if args.action == "delete":
        return {args.service: "deleted" if credentials.delete(args.service) else "not stored",
                "now": credentials.source(args.service) or "not set"}
    if args.action == "set":
        secret = (getpass.getpass(f"{args.service} key (hidden): ") if sys.stdin.isatty()
                  else sys.stdin.readline()).strip()
        if not secret or not all("!" <= char <= "~" for char in secret):
            raise JarvisError("Enter one key with no spaces. Nothing was stored.")
        credentials.store(args.service, seal(secret))
        return {args.service: "stored"}
    source = credentials.source(args.service)
    if source in {None, "stored"}:
        raise JarvisError(f"The {args.service} key is already stored." if source else
                          f"No {args.service} key is set in TOML or the environment.")
    credentials.store(args.service, credentials.sealed(args.service))
    place = ("the token line from your TOML file" if source == "config"
             else " or ".join(credentials.env[args.service]) + " from your Windows environment variables")
    return {args.service: "stored", "next": f"Remove {place}. Jarvis now uses the stored key."}
