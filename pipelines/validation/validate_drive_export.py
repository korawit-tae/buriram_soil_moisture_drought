import argparse
from pathlib import Path

import ee
import rasterio
from google.auth.transport.requests import AuthorizedSession


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True, help="Drive file name, for example buriram_validated_202209.tif")
    parser.add_argument("--folder-id", help="Limit the search to one Drive folder")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    ee.Initialize(project=args.project)
    session = AuthorizedSession(ee.data.get_persistent_credentials())
    query = f"name = '{args.name}' and trashed = false"
    if args.folder_id:
        query += f" and '{args.folder_id}' in parents"
    response = session.get(
        "https://www.googleapis.com/drive/v3/files",
        params={
            "q": query,
            "fields": "files(id,name,mimeType,size,createdTime)",
            "orderBy": "createdTime desc",
            "pageSize": 20,
        },
    )
    response.raise_for_status()
    files = response.json().get("files", [])
    if not files:
        raise RuntimeError(f"No Drive file named {args.name!r} found")
    selected_file = files[0]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    download = session.get(
        f"https://www.googleapis.com/drive/v3/files/{selected_file['id']}",
        params={"alt": "media"},
    )
    download.raise_for_status()
    output.write_bytes(download.content)

    with rasterio.open(output) as raster:
        print({
            "name": selected_file["name"],
            "createdTime": selected_file.get("createdTime"),
            "duplicate_name_count": len(files),
            "bytes": output.stat().st_size,
            "bands": raster.count,
            "band_descriptions": raster.descriptions,
            "crs": str(raster.crs),
            "bounds": tuple(raster.bounds),
            "width": raster.width,
            "height": raster.height,
            "nodata": raster.nodata,
            "dtypes": raster.dtypes,
        })


if __name__ == "__main__":
    main()
