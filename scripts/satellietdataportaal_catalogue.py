"""List what the Satellietdataportaal STAC API offers, as the satellietdataportaal driver sees it.

For each collection (or the ones named on the command line) it prints the id and title, and
for one item the RGB / IRG map tile layers the driver reads. Use it to find the ``dataset``
(collection id) for a request. The login comes from cubesip.yaml and is never printed.

    uv run python scripts/satellietdataportaal_catalogue.py
    uv run python scripts/satellietdataportaal_catalogue.py SuperView-NEO_Nederland --links

``--links`` also prints the item's links, properties and assets. Query strings are hidden,
since they may hold a token.
"""

from __future__ import annotations

import argparse
from urllib.parse import urljoin, urlparse

from cubesip.config import load_config
from cubesip.drivers import satellietdataportaal as sdp


def hide_query(href: str) -> str:
    """A URL without its query string (which may hold a token), marking that one was there."""
    url = urlparse(str(href))
    return url._replace(query="<hidden>" if url.query else "").geturl()


def show_links(item: dict) -> None:
    """Print an item's links and properties, and the asset fields other than href."""
    for link in item.get("links") or []:
        extra = {k: v for k, v in link.items() if k not in ("rel", "type", "href")}
        print(
            f"    link rel={link.get('rel')} type={link.get('type')} "
            f"href={hide_query(link.get('href', ''))} {extra or ''}"
        )
    for key, value in (item.get("properties") or {}).items():
        text = hide_query(value) if isinstance(value, str) and "://" in value else value
        print(f"    property {key}: {str(text)[:200]}")
    for key, asset in (item.get("assets") or {}).items():
        fields = {k: v for k, v in asset.items() if k not in ("href", "checksum")}
        print(f"    asset {key} {fields}")


def main() -> None:
    """Print the collections and, for each, the tile layers of one item."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("collections", nargs="*", help="collection ids (default: all)")
    parser.add_argument("--config", help="path to cubesip.yaml")
    parser.add_argument("--links", action="store_true", help="print the item's links")
    args = parser.parse_args()

    driver = sdp.SatellietdataportaalDriver(load_config(args.config))
    collections = driver.list_collections()
    print(f"{len(collections)} collection(s) at {driver.backend_url}\n")
    for collection in collections:
        cid = collection.get("id", "")
        if args.collections and cid not in args.collections:
            continue
        extent = (collection.get("extent") or {}).get("temporal", {}).get("interval", [[None]])
        print(f"{cid}: {collection.get('title', '')}  {extent[0] if extent else ''}")
        try:
            answer = driver._send(
                "POST",
                urljoin(driver.backend_url, "search"),
                json={"collections": [cid], "limit": 1},
            )
        except PermissionError as exc:
            print(f"    (no access: {exc})\n")
            continue
        features = sdp.as_page(answer)["features"]
        if not features:
            print("    (no items)\n")
            continue
        item = features[0]
        scene = sdp.parse_item(item)
        props = item.get("properties", {})
        print(f"    item {item.get('id')}  {props.get('datetime')}")
        if scene is None:
            print("    no RGB / IRG map tiles: not readable by the driver")
        else:
            print(f"    resolution {scene.gsd} m")
            for product, layer in sorted(scene.layers.items()):
                print(f"    {product} tiles: layer {layer.name}")
        if args.links:
            show_links(item)
        print()


if __name__ == "__main__":
    main()
