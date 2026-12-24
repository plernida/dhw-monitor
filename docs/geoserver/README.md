# GeoServer (WMS/WCS with a TIME dimension) from the archive – for the DMCR server

The COGs in `archive/cog/<layer>/<layer>_YYYYMMDD.tif` can be served as WMS/WCS by GeoServer 2.22+
(ImageMosaic store, one store per layer). Copy (or `rsync`) the gh-pages `archive/` folder to the server,
e.g. `/data/coral/archive/`, then for each layer (risk, hss, baa, dhw, hotspot, sst, sst_adj, ...):

1. Put `indexer.properties` and `timeregex.properties` (this folder) into `/data/coral/archive/cog/<layer>/`.
2. GeoServer: Stores > Add new store > ImageMosaic, URL `file:///data/coral/archive/cog/<layer>`.
3. Publish the layer; Dimensions tab: enable **Time**, presentation "List", default value "Use the biggest domain value".
4. Style: `risk.sld` (this folder) for `risk`/`hss`, a similar SLD for `baa`, a colour ramp for the others.
5. New daily files: run once a day after the archive sync
   `curl -u admin:*** -XPOST -H "Content-type: text/plain" -d "file:///data/coral/archive/cog/<layer>/<layer>_YYYYMMDD.tif" http://<server>/geoserver/rest/workspaces/coral/coveragestores/<layer>/external.imagemosaic`

WMS request (one day):
`/geoserver/coral/wms?service=WMS&version=1.3.0&request=GetMap&layers=coral:risk&time=2026-12-23&bbox=5.5,95.5,14,103.5&crs=EPSG:4326&width=800&height=850&format=image/png&transparent=true`
