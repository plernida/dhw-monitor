<?xml version="1.0" encoding="UTF-8"?>
<StyledLayerDescriptor version="1.0.0" xmlns="http://www.opengis.net/sld" xmlns:ogc="http://www.opengis.net/ogc">
  <NamedLayer><Name>risk</Name><UserStyle><Title>Project bleaching risk level 0-6 (HSS)</Title>
    <FeatureTypeStyle><Rule><RasterSymbolizer><Opacity>1.0</Opacity>
        <ColorMap type="values">
            <ColorMapEntry color="#C8FAFA" quantity="0" label="0 No Stress"/>
            <ColorMapEntry color="#FFF000" quantity="1" label="1 Watch"/>
            <ColorMapEntry color="#FAAA0A" quantity="2" label="2 Warning"/>
            <ColorMapEntry color="#F00000" quantity="3" label="3 Alert 1"/>
            <ColorMapEntry color="#960000" quantity="4" label="4 Alert 2"/>
            <ColorMapEntry color="#A05024" quantity="5" label="5 Alert 3"/>
            <ColorMapEntry color="#F000F0" quantity="6" label="6 Alert 4"/>
        </ColorMap>
    </RasterSymbolizer></Rule></FeatureTypeStyle>
  </UserStyle></NamedLayer>
</StyledLayerDescriptor>
