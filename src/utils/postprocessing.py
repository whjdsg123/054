import numpy as np
import cv2
from typing import List, Tuple, Optional


class PostProcessor:
    def __init__(self):
        pass
    
    def morphological_closing(
        self,
        mask: np.ndarray,
        kernel_size: int = 3,
        iterations: int = 1
    ) -> np.ndarray:
        if len(mask.shape) == 3:
            mask = mask[..., 0]
        
        binary_mask = (mask > 127).astype(np.uint8)
        
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size)
        )
        
        closed = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=iterations
        )
        
        return closed * 255
    
    def morphological_opening(
        self,
        mask: np.ndarray,
        kernel_size: int = 3,
        iterations: int = 1
    ) -> np.ndarray:
        if len(mask.shape) == 3:
            mask = mask[..., 0]
        
        binary_mask = (mask > 127).astype(np.uint8)
        
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size)
        )
        
        opened = cv2.morphologyEx(
            binary_mask,
            cv2.MORPH_OPEN,
            kernel,
            iterations=iterations
        )
        
        return opened * 255
    
    def remove_small_objects(
        self,
        mask: np.ndarray,
        min_size: int = 100,
        connectivity: int = 8
    ) -> np.ndarray:
        if len(mask.shape) == 3:
            mask = mask[..., 0]
        
        binary_mask = (mask > 127).astype(np.uint8)
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=connectivity
        )
        
        result = np.zeros_like(binary_mask)
        
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_size:
                result[labels == i] = 255
        
        return result
    
    def fill_holes(
        self,
        mask: np.ndarray
    ) -> np.ndarray:
        if len(mask.shape) == 3:
            mask = mask[..., 0]
        
        binary_mask = (mask > 127).astype(np.uint8)
        
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        result = np.zeros_like(binary_mask)
        for contour in contours:
            cv2.drawContours(result, [contour], 0, 255, -1)
        
        return result
    
    def smooth_contours(
        self,
        mask: np.ndarray,
        epsilon_factor: float = 0.01
    ) -> np.ndarray:
        if len(mask.shape) == 3:
            mask = mask[..., 0]
        
        binary_mask = (mask > 127).astype(np.uint8)
        
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        result = np.zeros_like(binary_mask)
        
        for contour in contours:
            epsilon = epsilon_factor * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            cv2.drawContours(result, [approx], 0, 255, -1)
        
        return result
    
    def extract_contours(
        self,
        mask: np.ndarray,
        method: str = 'simple'
    ) -> List[np.ndarray]:
        if len(mask.shape) == 3:
            mask = mask[..., 0]
        
        binary_mask = (mask > 127).astype(np.uint8)
        
        approx_method = cv2.CHAIN_APPROX_SIMPLE if method == 'simple' else cv2.CHAIN_APPROX_NONE
        
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            approx_method
        )
        
        return contours
    
    def get_contour_properties(
        self,
        contour: np.ndarray,
        pixel_resolution: float = 1.0
    ) -> dict:
        area = cv2.contourArea(contour) * (pixel_resolution ** 2)
        perimeter = cv2.arcLength(contour, True) * pixel_resolution
        
        x, y, w, h = cv2.boundingRect(contour)
        bounding_box = {
            'x': x,
            'y': y,
            'width': w,
            'height': h,
            'area': w * h * (pixel_resolution ** 2)
        }
        
        if len(contour) >= 5:
            (cx, cy), (major_axis, minor_axis), angle = cv2.fitEllipse(contour)
            ellipse = {
                'center': (cx, cy),
                'major_axis': major_axis * pixel_resolution,
                'minor_axis': minor_axis * pixel_resolution,
                'angle': angle
            }
        else:
            ellipse = None
        
        if area > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        else:
            circularity = 0
        
        moments = cv2.moments(contour)
        if moments['m00'] != 0:
            centroid = (
                moments['m10'] / moments['m00'],
                moments['m01'] / moments['m00']
            )
        else:
            centroid = (0, 0)
        
        return {
            'area': area,
            'perimeter': perimeter,
            'bounding_box': bounding_box,
            'ellipse': ellipse,
            'circularity': circularity,
            'centroid': centroid
        }
    
    def get_all_contour_properties(
        self,
        contours: List[np.ndarray],
        pixel_resolution: float = 1.0
    ) -> List[dict]:
        properties = []
        for i, contour in enumerate(contours):
            props = self.get_contour_properties(contour, pixel_resolution)
            props['index'] = i
            properties.append(props)
        return properties
    
    def apply_full_pipeline(
        self,
        mask: np.ndarray,
        kernel_size: int = 3,
        min_object_size: int = 100,
        fill_holes: bool = True
    ) -> np.ndarray:
        result = mask.copy()
        
        result = self.morphological_closing(result, kernel_size=kernel_size)
        
        if fill_holes:
            result = self.fill_holes(result)
        
        result = self.remove_small_objects(result, min_size=min_object_size)
        
        return result
