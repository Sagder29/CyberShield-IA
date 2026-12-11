"""Características locales: no hace solicitudes de red ni abre enlaces."""
from urllib.parse import urlsplit
import ipaddress
import numpy as np

NAMES = ['Longitud sin esquema', 'Longitud del host', 'Puntos en host',
         'Guiones en host', 'Dígitos en URL', 'Longitud de ruta',
         'Longitud de consulta', 'Host es IP', 'Símbolos especiales']


def parse_url(url):
    s = str(url).strip()
    if not s or any(c.isspace() for c in s):
        raise ValueError('URL vacía o con espacios')
    p = urlsplit(s if '://' in s else 'https://' + s)
    if p.scheme.lower() not in ('http', 'https') or not p.hostname:
        raise ValueError('Se necesita una URL HTTP/HTTPS con host')
    return p


def hostname(url):
    return parse_url(url).hostname.lower().rstrip('.')


def extract(url):
    p = parse_url(url)
    host = p.hostname.lower().rstrip('.')
    body = p.netloc + p.path + ('?' + p.query if p.query else '')
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0
    return np.array([len(body), len(host), host.count('.'), host.count('-'),
                     sum(c.isdigit() for c in body), len(p.path), len(p.query),
                     is_ip, sum(body.count(c) for c in '@%=&_')], dtype=float)
