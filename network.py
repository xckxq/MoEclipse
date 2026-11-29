"""Apply the Demo profile inside its disposable Linux network namespace."""

import json
from pathlib import Path
import subprocess

from runtime import loopback_bytes

PROFILES = Path(__file__).resolve().parent / "network_profiles.json"


def configure(name):
    profile = json.loads(PROFILES.read_bytes())[name]
    loopback_bytes()  # Do not modify the host or an attached interface.
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    if name == "local":
        return profile

    reserved = profile["reserved_readout_ports"]
    subprocess.run(["sysctl", "-qw", f"net.ipv4.ip_local_reserved_ports={reserved}"], check=True)
    commands = ["qdisc add dev lo root handle 1: htb default 30"]
    for handle in ("10", "20"):
        class_id = f"1:{handle}"
        rate, burst = profile["rate"], profile["burst"]
        commands.append(f"class add dev lo parent 1: classid {class_id} htb "
                        f"rate {rate} ceil {rate} burst {burst} cburst {burst}")
        commands.append(f"qdisc add dev lo parent {class_id} handle {handle}: netem "
                        f"limit {profile['queue_packets']} delay {profile['one_way_delay']}")
    ports = profile["service_ports"] + list(range(*profile["front_ports"])) + list(range(*profile["readout_ports"]))
    for field, class_id in (("sport", "1:10"), ("dport", "1:20")):
        for port in ports:
            commands.append("filter add dev lo parent 1: protocol ip prio 1 u32 "
                            f"match ip protocol 6 0xff match ip {field} {port} 0xffff flowid {class_id}")
    for kind, class_id in ((0, "1:10"), (8, "1:20")):
        commands.append("filter add dev lo parent 1: protocol ip prio 2 u32 "
                        f"match ip protocol 1 0xff match u8 {kind} 0xff at 20 flowid {class_id}")
    subprocess.run(["tc", "-batch", "-"], input="\n".join(commands) + "\n", text=True, check=True)
    return profile
