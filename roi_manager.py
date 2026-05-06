"""
roi_manager.py
Stub for ROI management (draw polygons, check membership).
This file contains scaffolding to implement feature #7 when needed.
"""
class ROIManager:
    def __init__(self):
        self.polygons = []

    def add_polygon(self, poly):
        self.polygons.append(poly)

    def is_inside(self, bbox):
        # Not implemented; return True to accept all
        return True
