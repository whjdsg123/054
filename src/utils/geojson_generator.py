import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple


class GeoJSONGenerator:
    def __init__(self):
        pass
    
    def contour_to_geojson_polygon(
        self,
        contour: np.ndarray,
        image_size: Tuple[int, int],
        coordinate_offset: Tuple[float, float] = (0.0, 0.0),
        pixel_resolution: float = 1.0
    ) -> Dict[str, Any]:
        if len(contour.shape) == 3:
            contour = contour.squeeze(1)
        
        coordinates = []
        for point in contour:
            x = coordinate_offset[0] + point[0] * pixel_resolution
            y = coordinate_offset[1] + (image_size[0] - point[1]) * pixel_resolution
            coordinates.append([x, y])
        
        if len(coordinates) > 0:
            coordinates.append(coordinates[0])
        
        return {
            'type': 'Polygon',
            'coordinates': [coordinates]
        }
    
    def contours_to_geojson(
        self,
        contours: List[np.ndarray],
        image_size: Tuple[int, int],
        coordinate_offset: Tuple[float, float] = (0.0, 0.0),
        pixel_resolution: float = 1.0,
        properties: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        features = []
        
        for i, contour in enumerate(contours):
            if len(contour) < 3:
                continue
            
            geometry = self.contour_to_geojson_polygon(
                contour, image_size, coordinate_offset, pixel_resolution
            )
            
            feature_properties = {
                'id': i,
                'building_index': i
            }
            
            if properties and i < len(properties):
                feature_properties.update(properties[i])
            
            feature = {
                'type': 'Feature',
                'geometry': geometry,
                'properties': feature_properties
            }
            
            features.append(feature)
        
        feature_collection = {
            'type': 'FeatureCollection',
            'features': features,
            'crs': {
                'type': 'name',
                'properties': {
                    'name': 'urn:ogc:def:crs:EPSG::3857'
                }
            },
            'metadata': {
                'image_size': image_size,
                'coordinate_offset': coordinate_offset,
                'pixel_resolution': pixel_resolution,
                'building_count': len(features),
                'generated_at': self._get_timestamp()
            }
        }
        
        return feature_collection
    
    def mask_to_geojson(
        self,
        mask: np.ndarray,
        coordinate_offset: Tuple[float, float] = (0.0, 0.0),
        pixel_resolution: float = 1.0,
        include_properties: bool = True
    ) -> Dict[str, Any]:
        from src.utils.postprocessing import PostProcessor
        
        post_processor = PostProcessor()
        contours = post_processor.extract_contours(mask)
        
        properties = None
        if include_properties:
            properties = post_processor.get_all_contour_properties(
                contours, pixel_resolution
            )
        
        image_size = mask.shape[:2] if len(mask.shape) >= 2 else (256, 256)
        
        return self.contours_to_geojson(
            contours, image_size, coordinate_offset, pixel_resolution, properties
        )
    
    def save_geojson(
        self,
        geojson_data: Dict[str, Any],
        filepath: str,
        indent: int = 2
    ):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(geojson_data, f, indent=indent, ensure_ascii=False)
    
    def load_geojson(self, filepath: str) -> Dict[str, Any]:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def geojson_to_geojsonl(
        self,
        geojson_data: Dict[str, Any],
        filepath: str
    ):
        with open(filepath, 'w', encoding='utf-8') as f:
            for feature in geojson_data.get('features', []):
                f.write(json.dumps(feature, ensure_ascii=False) + '\n')
    
    def calculate_statistics(
        self,
        geojson_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        features = geojson_data.get('features', [])
        
        areas = []
        perimeters = []
        circularities = []
        
        for feature in features:
            props = feature.get('properties', {})
            if 'area' in props:
                areas.append(props['area'])
            if 'perimeter' in props:
                perimeters.append(props['perimeter'])
            if 'circularity' in props:
                circularities.append(props['circularity'])
        
        return {
            'total_buildings': len(features),
            'total_area': sum(areas) if areas else 0.0,
            'min_area': min(areas) if areas else 0.0,
            'max_area': max(areas) if areas else 0.0,
            'mean_area': np.mean(areas) if areas else 0.0,
            'std_area': np.std(areas) if areas else 0.0,
            'total_perimeter': sum(perimeters) if perimeters else 0.0,
            'mean_perimeter': np.mean(perimeters) if perimeters else 0.0,
            'mean_circularity': np.mean(circularities) if circularities else 0.0
        }
    
    def filter_by_area(
        self,
        geojson_data: Dict[str, Any],
        min_area: Optional[float] = None,
        max_area: Optional[float] = None
    ) -> Dict[str, Any]:
        filtered_features = []
        
        for feature in geojson_data.get('features', []):
            props = feature.get('properties', {})
            area = props.get('area', 0)
            
            include = True
            if min_area is not None and area < min_area:
                include = False
            if max_area is not None and area > max_area:
                include = False
            
            if include:
                filtered_features.append(feature)
        
        result = geojson_data.copy()
        result['features'] = filtered_features
        
        if 'metadata' in result:
            result['metadata']['building_count'] = len(filtered_features)
        
        return result
    
    def simplify_geometries(
        self,
        geojson_data: Dict[str, Any],
        tolerance: float = 1.0
    ) -> Dict[str, Any]:
        from shapely.geometry import shape
        from shapely.geometry import mapping
        
        simplified_features = []
        
        for feature in geojson_data.get('features', []):
            try:
                geometry = feature['geometry']
                shapely_geom = shape(geometry)
                simplified = shapely_geom.simplify(tolerance)
                simplified_feature = feature.copy()
                simplified_feature['geometry'] = mapping(simplified)
                simplified_features.append(simplified_feature)
            except Exception:
                simplified_features.append(feature)
        
        result = geojson_data.copy()
        result['features'] = simplified_features
        
        return result
    
    def _get_timestamp(self) -> str:
        from datetime import datetime
        return datetime.now().isoformat()


def geojson_to_kml(
    geojson_data: Dict[str, Any],
    filepath: str,
    name_field: str = 'id'
):
    kml_content = '''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>Building Extraction Results</name>
    <Style id="buildingStyle">
      <LineStyle>
        <color>ff0000ff</color>
        <width>2</width>
      </LineStyle>
      <PolyStyle>
        <color>7f00ff00</color>
      </PolyStyle>
    </Style>
'''
    
    for feature in geojson_data.get('features', []):
        geometry = feature.get('geometry', {})
        properties = feature.get('properties', {})
        
        if geometry.get('type') == 'Polygon':
            coordinates = geometry.get('coordinates', [[]])
            if coordinates:
                coord_str = ' '.join([f'{c[0]},{c[1]},0' for c in coordinates[0]])
                
                kml_content += f'''    <Placemark>
      <name>Building {properties.get(name_field, 'Unknown')}</name>
      <styleUrl>#buildingStyle</styleUrl>
      <Polygon>
        <outerBoundaryIs>
          <LinearRing>
            <coordinates>{coord_str}</coordinates>
          </LinearRing>
        </outerBoundaryIs>
      </Polygon>
    </Placemark>
'''
    
    kml_content += '''  </Document>
</kml>'''
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(kml_content)
