# Landsat–MODIS workflow for the River Raisin watershed

```mermaid
---
config:
  theme: base
  htmlLabels: false
  fontFamily: "Arial, sans-serif"
  themeVariables:
    fontFamily: "Arial, sans-serif"
    fontSize: "17px"
    primaryColor: "#ffffff"
    primaryTextColor: "#1f2933"
    primaryBorderColor: "#52616b"
    lineColor: "#52616b"
    textColor: "#1f2933"
  flowchart:
    curve: linear
    nodeSpacing: 28
    rankSpacing: 32
    wrappingWidth: 312
---
flowchart TB
    accTitle: Landsat–MODIS reflectance reconstruction and validation
    accDescr: Restore Landsat and MODIS before fusion, then calculate NDVI. Separate Landsat holdouts test gap filling and fusion.

    landsat["Landsat surface reflectance<br/>30 m"]
    modis["MODIS surface reflectance<br/>500 m daily product"]

    landsat --> landsatFill["Mask clouds and shadows<br/>Fill gaps on Landsat dates<br/>Temporal, global, adaptive"]
    modis --> modisFill["Screen MODIS quality flags<br/>Fill gaps on the native grid<br/>Resample to the 30 m grid"]

    landsatFill --> pairs["Pair restored images on usable dates<br/>Calculate Landsat − MODIS by band"]
    modisFill --> pairs
    pairs --> fusion["Interpolate earlier and later differences<br/>Add to target-day MODIS reflectance"]
    modisFill --> fusion

    fusion --> ndvi["Daily reflectance estimates at 30 m<br/>Calculate NDVI from red and NIR"]
    ndvi --> series["Pixel and field-mean NDVI<br/>time series"]
    ndvi -.-> holdouts["Validation<br/>Mask clear pixels for gap filling<br/>Withhold Landsat dates for fusion"]

    classDef input fill:#ffffff,stroke:#52616b,color:#1f2933
    classDef result fill:#e9f2f2,stroke:#356463,color:#1f2933
    classDef validation fill:#f5f5f5,stroke:#52616b,color:#1f2933,stroke-dasharray:4 3
    class landsat,modis input
    class ndvi,series result
    class holdouts validation
```

**Suggested caption.** Landsat and MODIS MCD43A4.061 each undergo quality screening
and gap filling before fusion. Gap filling uses temporal interpolation followed by
scene-wide and class-specific corrections where supported. False-color composites
of near infrared, red, and green show the Landsat restoration stages. Restored
Landsat and MODIS pairs supply the reflectance differences used to estimate
reflectance between Landsat acquisitions. NIR is near infrared. The dashed box
lists the two validation experiments. The Clayton tests compare adaptive correction with ridge
and neighborhood boosting on withheld clear pixels. The River Raisin fusion
pilot withholds the entire target Landsat acquisition and compares the fusion
with Landsat-only interpolation and restored MODIS on shared valid pixels.
Accuracy and coverage are reported separately.

Study details are in the [Clayton field comparison](../../docs/FIELD_COMPARISON.md)
and the [River Raisin pilot](../../docs/WATERSHED_PILOT.md).
