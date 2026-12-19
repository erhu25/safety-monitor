"""Stage 30 (AIO-341): which network path does each phone stream take?  Recorded into session.json at the start of a recording.

Per phone: the address type of the stream host (lan / tailscale / other) and, for a tailscale address, direct or relay from the read-only
`tailscale status --json`.  Anything that cannot be found is 'unknown' with a reason; a recording never fails because of this module.
Only the one peer that owns the phone's address is looked at, only 'direct' / 'relay' is kept: no keys, no tokens, no other peer's data."""
import ipaddress
import json
import subprocess
from urllib.parse import urlparse

SCHEMA = 'stage30-network/1'
TAILSCALE_TIMEOUT_S = 5
TS_V4 = ipaddress.ip_network('100.64.0.0/10')
TS_V6 = ipaddress.ip_network('fd7a:115c:a1e0::/48')


def address_type(host):
    """-> 'lan' | 'tailscale' | 'other' | 'unknown' (host that is not an IP literal, e.g. a name: cannot be classed without a lookup)"""
    try:
        ip = ipaddress.ip_address(host.strip('[]'))
    except ValueError:
        return 'unknown'
    if ip in TS_V4 or ip in TS_V6:
        return 'tailscale'
    if ip.is_private or ip.is_link_local or ip.is_loopback:
        return 'lan'
    return 'other'


def run_tailscale(timeout_s=TAILSCALE_TIMEOUT_S, runner=subprocess.run):
    """-> (parsed status dict or None, reason or None).  Read-only `tailscale status --json`, bounded by a timeout."""
    try:
        p = runner(['tailscale', 'status', '--json'], capture_output=True, text=True, timeout=timeout_s)
    except FileNotFoundError:
        return None, 'tailscale command not installed'
    except subprocess.TimeoutExpired:
        return None, f'tailscale status timed out after {timeout_s} s'
    except OSError as e:
        return None, f'tailscale status could not run: {type(e).__name__}'
    if p.returncode != 0:
        return None, f'tailscale status exit code {p.returncode}'
    try:
        doc = json.loads(p.stdout)
    except ValueError:
        return None, 'tailscale status output is not json'
    return (doc, None) if isinstance(doc, dict) else (None, 'tailscale status output is not an object')


def peer_path(status, host):
    """-> ('direct'|'relay'|'unknown', reason or None) for the peer owning `host`"""
    for peer in (status.get('Peer') or {}).values():
        if host in (peer.get('TailscaleIPs') or []):
            if peer.get('CurAddr'):
                return 'direct', None
            if peer.get('Relay'):
                return 'relay', None
            return 'unknown', 'peer has neither CurAddr nor Relay (idle, no path yet)'
    return 'unknown', 'address is not a peer of this machine'


def describe_phones(urls, status_fn=run_tailscale):
    """urls: {camera: stream url} -> session.json 'network' block.  Never raises."""
    out = {'schema': SCHEMA, 'phones': {}}
    cache = []
    for cam, url in urls.items():
        try:
            host = urlparse(url).hostname or ''
        except ValueError:
            host = ''
        rec = {'host': host, 'address_type': address_type(host), 'path': None, 'path_reason': None}
        if rec['address_type'] == 'tailscale':
            if not cache:
                try:
                    cache.append(status_fn())
                except Exception as e:      # a recording must never fail here
                    cache.append((None, f'tailscale status failed: {type(e).__name__}'))
            st, why = cache[0]
            rec['path'], rec['path_reason'] = ('unknown', why) if st is None else peer_path(st, host)
        else:
            rec['path_reason'] = 'not a tailscale address' if rec['address_type'] != 'unknown' else 'host is not an IP address'
        out['phones'][cam] = rec
    return out
