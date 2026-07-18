# Data provenance, licensing and attribution

## NYC Taxi & Limousine Commission

Trip records and taxi-zone geometry come from the [NYC Taxi & Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). TLC states that trip records are supplied by authorised technology providers and that it does not guarantee their accuracy.

Raw TLC files are excluded from this repository. The downloader retrieves them from the official source.

## OpenStreetMap

Road-network data is © OpenStreetMap contributors and available under the Open Database License. Required attribution and licence information are available at [openstreetmap.org/copyright](https://www.openstreetmap.org/copyright).

The included zone-pair route matrix contains values derived from OpenStreetMap road data. Any redistribution or downstream use must preserve the applicable OpenStreetMap attribution and comply with the ODbL.

The project downloads the road graph through OSMnx, caches it locally and performs shortest-path calculations locally. Public routing demo servers are not used for bulk feature generation.

## Code

Project source code is released under the MIT License in `LICENSE`. The MIT License does not replace or override the licences and terms attached to the source datasets.
