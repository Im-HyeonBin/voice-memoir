#!/bin/sh
# Block new outgoing connections from the Voice Excavation container (bridge br-voice).
# Even if the container is taken over while parsing a file someone else uploaded, it cannot send recordings out or move into the home LAN
# (Proxmox, other VMs). Responses to requests that came in through the tunnel (already established connections) are left alone.
# Install: sudo install -m 755 deploy/egress.sh /usr/local/sbin/voice-egress.sh
#       sudo install -m 644 deploy/voice-egress.service /etc/systemd/system/ && sudo systemctl enable --now voice-egress
set -e
add() {  # insert at the front only if the same rule is not already there
  chain=$1; shift
  iptables -C "$chain" "$@" 2>/dev/null || iptables -I "$chain" "$@"
}
add DOCKER-USER -i br-voice -m conntrack --ctstate NEW -j DROP   # container -> internet and internal network
add INPUT -i br-voice -m conntrack --ctstate NEW -j DROP         # container -> this server itself (SSH, etc.)
