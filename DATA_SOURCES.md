# Data Sources

This table lists the source datasets used by the reproducibility workflow. Always check the source pages before publishing derived data, because terms and catalog metadata can change.

| Source | Official URL | Access | Version or asset used here | Role in workflow | Terms note |
|---|---|---|---|---|---|
| INPE BDQueimadas reference fire detections | https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_sat_ref/ | Annual ZIP files, downloaded by `make ingest-bdq` | `focos_br_ref_2019.zip` through `focos_br_ref_2025.zip` | Positive active-fire labels | Follow INPE/Queimadas attribution and use guidance. |
| CNUC, MMA | https://dados.mma.gov.br/dataset/unidadesdeconservacao | CKAN resources, downloaded by `make ingest-cnuc` | Latest configured CSV and polygon resources | Conservation-unit reference data | Follow MMA open-data terms and resource metadata. |
| IDE-Sisema/IEF UC and ZA layers | https://visualizador.idesisema.meioambiente.mg.gov.br/ | Manual download from the official IEF page | User-provided ZIP files for UC and Zona de Amortecimento layers | AOI boundaries and buffer zones | Manual review required before redistribution. |
| geobr | https://ipeagit.github.io/geobr/ | Python package | Configured state and biome boundaries | Minas Gerais and Cerrado-MG masks | See geobr package license and citation guidance. |
| MapBiomas land cover | https://brasil.mapbiomas.org/en/codigos-e-ferramentas/ | GEE public assets | Collection 9 asset `projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1` | Positive filtering and land-cover masks | Follow MapBiomas terms of use and citation guidance. |
| ERA5-Land Daily Aggregated | https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR | GEE image collection | `ECMWF/ERA5_LAND/DAILY_AGGR` | Stage 1 atmospheric covariates | Follow ECMWF, Copernicus, and Earth Engine attribution requirements. |
| MODIS Terra vegetation indices | https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD13Q1 | GEE image collection | `MODIS/061/MOD13Q1` | Stage 2 NDVI | LP DAAC MODIS products have no restrictions on subsequent use, sale, or redistribution according to the catalog page. |
| MODIS Terra surface reflectance | https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD09GA | GEE image collection | `MODIS/061/MOD09GA` | Stage 2 NDWI | Follow NASA LP DAAC citation guidance. |
| MODIS Terra land surface temperature | https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD11A1 | GEE image collection | `MODIS/061/MOD11A1` | Stage 2 LST | LP DAAC MODIS products have no restrictions on subsequent use, sale, or redistribution according to the catalog page. |
| NASA SRTM 30 m | https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003 | GEE image | `USGS/SRTMGL1_003` | Stage 3 slope and aspect | Follow NASA, USGS, and JPL-Caltech attribution guidance. |
| ESA WorldCover 10 m | https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v200 | GEE image collection | `ESA/WorldCover/v200` | Stage 3 built-up proximity | Follow ESA WorldCover license and citation guidance. |
| Copernicus DEM GLO-30 | https://planetarycomputer.microsoft.com/catalog | Microsoft Planetary Computer STAC | `cop-dem-glo-30` collection, when used as local DEM source | Optional high-resolution elevation support | Follow Copernicus DEM and Planetary Computer terms. |

## Manual Source

IDE-Sisema/IEF data is intentionally manual. Download the official UC and ZA files from the provided page (Habilitar Camadas -> Restrição Ambiental -> Zonas de Amortecimento de Unidades de Conservação (IEF) -> Zonas de amortecimento de UCs definidas em Plano de Manejo and Zonas de amortecimento de UCs definidas por raio de 3km) or access both ZA download pages at https://idesisema.meioambiente.mg.gov.br/geonetwork/srv/por/catalog.search#/metadata/4877144f-7db7-40b7-91cb-707783952055 and https://idesisema.meioambiente.mg.gov.br/geonetwork/srv/por/catalog.search#/metadata/433a91d2-b675-4f0b-af4b-c0327539f59f, place them under `data/raw/ide_sisema/`, and set the expected paths in `config/config.yaml`. The workflow does not guess deep download URLs for these files.

