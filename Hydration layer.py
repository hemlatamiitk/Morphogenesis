"""
Biofilm Water-Layer Thickness Analysis Pipeline.
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

# ============================================================
# USER SETTINGS
# ============================================================
# Set the input folder containing microscopy images.
INPUT_FOLDER = r"path/to/input_images"

# Set the folder where all results will be saved.
OUTPUT_FOLDER = r"path/to/output_results"

# Set the pixel-to-micrometer conversion factor from microscope calibration.
UM_PER_PIXEL = 1.0

# Main analysis parameters.
SMOOTHING_WINDOW = 15
TANGENT_HALF_WINDOW = 2
TANGENT_DRAW_EVERY = 5
TANGENT_LENGTH = 20
TANGENT_NORMAL_STEP = 0.5
TANGENT_MAX_DISTANCE = 600
MIN_ENDPOINT_DISTANCE = 50
MIN_CENTER_DISTANCE = 3
CHECK_LINE_INTERSECTION = True
MAXIMUM_DT_LINES = 10

# Supported image formats.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


# ============================================================
# OUTPUT FOLDERS
# ============================================================
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
ENHANCED_FOLDER = os.path.join(OUTPUT_FOLDER, "enhanced_images")
WATER_FOLDER = os.path.join(OUTPUT_FOLDER, "water_layer_masks")
OVERLAY_FOLDER = os.path.join(OUTPUT_FOLDER, "overlay_images")
PLOT_FOLDER = os.path.join(OUTPUT_FOLDER, "intensity_plots")
DT_LINE_FOLDER = os.path.join(OUTPUT_FOLDER, "distance_transform_lines")
CENTERLINE_FOLDER = os.path.join(OUTPUT_FOLDER, "centerline_images")
DT_COLORMAP_FOLDER = os.path.join(OUTPUT_FOLDER, "distance_transform_colormaps")
TANGENTIAL_FOLDER = os.path.join(OUTPUT_FOLDER, "tangential_method_images")
LOCAL_INNER_FOLDER = os.path.join(TANGENTIAL_FOLDER, "local_inner")
LOCAL_OUTER_FOLDER = os.path.join(TANGENTIAL_FOLDER, "local_outer")
RADIAL_INNER_FOLDER = os.path.join(TANGENTIAL_FOLDER, "radial_inner")
RADIAL_OUTER_FOLDER = os.path.join(TANGENTIAL_FOLDER, "radial_outer")

for folder in [ENHANCED_FOLDER, WATER_FOLDER, OVERLAY_FOLDER, PLOT_FOLDER, DT_LINE_FOLDER, CENTERLINE_FOLDER, DT_COLORMAP_FOLDER, TANGENTIAL_FOLDER, LOCAL_INNER_FOLDER, LOCAL_OUTER_FOLDER, RADIAL_INNER_FOLDER, RADIAL_OUTER_FOLDER]:
    os.makedirs(folder, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def smooth_closed_contour(points, window):
    """Smooth a closed contour using a circular moving average."""
    points = np.asarray(points, dtype=float)
    if window < 3:
        return points.copy()
    if window % 2 == 0:
        window += 1
    half_window = window // 2
    smoothed_points = np.zeros_like(points)
    for index in range(len(points)):
        indices = [(index + offset) % len(points) for offset in range(-half_window, half_window + 1)]
        smoothed_points[index] = np.mean(points[indices], axis=0)
    return smoothed_points


def point_inside_mask(mask, point):
    """Check whether a point lies inside a binary mask."""
    x, y = int(round(point[0])), int(round(point[1]))
    if x < 0 or x >= mask.shape[1] or y < 0 or y >= mask.shape[0]:
        return False
    return mask[y, x] > 0


def get_local_tangent(points, index, half_window):
    """Calculate the local tangent direction at a contour point."""
    point_before = points[(index - half_window) % len(points)]
    point_after = points[(index + half_window) % len(points)]
    tangent = point_after - point_before
    length = np.linalg.norm(tangent)
    return None if length == 0 else tangent / length


def trace_to_target(start, direction, target_contour, target_type, water_mask):
    """Trace from a contour point until the target boundary is reached."""
    direction = direction / np.linalg.norm(direction)
    target_contour = np.round(target_contour).astype(np.int32)
    previous_water_point = None
    entered_water = False
    for step in range(1, int(TANGENT_MAX_DISTANCE / TANGENT_NORMAL_STEP) + 1):
        point = start + direction * (step * TANGENT_NORMAL_STEP)
        if point[0] < 0 or point[0] >= water_mask.shape[1] or point[1] < 0 or point[1] >= water_mask.shape[0]:
            return None
        target_value = cv2.pointPolygonTest(target_contour, (float(point[0]), float(point[1])), False)
        inside_water = point_inside_mask(water_mask, point)
        if inside_water:
            entered_water = True
            previous_water_point = point.copy()
        elif not entered_water:
            continue
        elif previous_water_point is not None:
            return previous_water_point
        else:
            return None
        if entered_water:
            if (target_type == "outer" and target_value < 0) or (target_type == "inner" and target_value >= 0):
                return previous_water_point if previous_water_point is not None else None
    return None


def choose_direction(start, normal, target_contour, target_type, water_mask):
    """Choose the shorter valid normal direction from a contour point."""
    normal = normal / np.linalg.norm(normal)
    candidates = []
    for direction in [normal, -normal]:
        end_point = trace_to_target(start, direction, target_contour, target_type, water_mask)
        if end_point is not None and np.linalg.norm(end_point - start) > 2:
            candidates.append((np.linalg.norm(end_point - start), direction, end_point))
    if not candidates:
        return None, None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], candidates[0][2]


def segments_intersect(start_1, end_1, start_2, end_2):
    """Check whether two line segments intersect."""
    def orientation(a, b, c):
        value = (b[1] - a[1]) * (c[0] - b[0]) - (b[0] - a[0]) * (c[1] - b[1])
        return 0 if abs(value) < 1e-9 else (1 if value > 0 else 2)

    def on_segment(a, b, c):
        return min(a[0], c[0]) <= b[0] <= max(a[0], c[0]) and min(a[1], c[1]) <= b[1] <= max(a[1], c[1])

    o1, o2 = orientation(start_1, end_1, start_2), orientation(start_1, end_1, end_2)
    o3, o4 = orientation(start_2, end_2, start_1), orientation(start_2, end_2, end_1)
    if o1 != o2 and o3 != o4:
        return True
    return (o1 == 0 and on_segment(start_1, start_2, end_1)) or (o2 == 0 and on_segment(start_1, end_2, end_1)) or (o3 == 0 and on_segment(start_2, start_1, end_2)) or (o4 == 0 and on_segment(start_2, end_1, end_2))


def is_duplicate_measurement(start, end, accepted_measurements):
    """Reject duplicate or overlapping thickness measurements."""
    for measurement in accepted_measurements:
        if np.linalg.norm(start - measurement["start"]) < MIN_CENTER_DISTANCE and np.linalg.norm(end - measurement["end"]) < MIN_ENDPOINT_DISTANCE:
            return True
        if CHECK_LINE_INTERSECTION and segments_intersect(start, end, measurement["start"], measurement["end"]):
            return True
    return False


def measure_tangent_method(water_mask, start_contour, target_contour, center, image, image_name, output_folder, method_type, contour_type):
    """Measure water-layer thickness using local- or radial-tangent directions."""
    start_contour = smooth_closed_contour(start_contour, SMOOTHING_WINDOW)
    target_contour = smooth_closed_contour(target_contour, SMOOTHING_WINDOW)
    output_image = image.copy()
    target_type = "outer" if contour_type == "inner" else "inner"
    candidates = []

    # Generate candidate measurements along the starting contour.
    for index in range(0, len(start_contour), TANGENT_DRAW_EVERY):
        point = start_contour[index]
        if method_type == "local":
            tangent = get_local_tangent(start_contour, index, TANGENT_HALF_WINDOW)
            if tangent is None:
                continue
            normal = np.array([-tangent[1], tangent[0]])
        else:
            radial = point - center
            radial_length = np.linalg.norm(radial)
            if radial_length == 0:
                continue
            radial = radial / radial_length
            normal = radial
            tangent = np.array([-radial[1], radial[0]])
        direction, end_point = choose_direction(point, normal, target_contour, target_type, water_mask)
        if direction is None or end_point is None:
            continue
        width = np.linalg.norm(end_point - point)
        if width > 2:
            candidates.append({"start": point.copy(), "end": end_point, "width": width, "tangent": tangent, "point": point})

    # Remove overlapping or duplicate measurements.
    candidates.sort(key=lambda item: item["width"])
    accepted_measurements = []
    for candidate in candidates:
        if not is_duplicate_measurement(candidate["start"], candidate["end"], accepted_measurements):
            accepted_measurements.append(candidate)

    # Draw accepted measurements.
    measured_widths = []
    for measurement in accepted_measurements:
        measured_widths.append(measurement["width"])
        tangent_start = measurement["point"] - measurement["tangent"] * TANGENT_LENGTH
        tangent_end = measurement["point"] + measurement["tangent"] * TANGENT_LENGTH
        cv2.line(output_image, tuple(np.round(tangent_start).astype(int)), tuple(np.round(tangent_end).astype(int)), (0, 255, 0), 1)
        cv2.line(output_image, tuple(np.round(measurement["start"]).astype(int)), tuple(np.round(measurement["end"]).astype(int)), (0, 0, 255), 2)
        cv2.circle(output_image, tuple(np.round(measurement["point"]).astype(int)), 2, (255, 0, 255), -1)

    # Save the annotated measurement image.
    cv2.imwrite(os.path.join(output_folder, f"{image_name}_{method_type}_{contour_type}.png"), output_image)

    # Calculate summary statistics.
    if measured_widths:
        mean_px, median_px, max_px = np.mean(measured_widths), np.median(measured_widths), np.max(measured_widths)
    else:
        mean_px = median_px = max_px = 0
    return {"mean_px": mean_px, "median_px": median_px, "max_px": max_px, "mean_um": mean_px * UM_PER_PIXEL, "median_um": median_px * UM_PER_PIXEL, "max_um": max_px * UM_PER_PIXEL, "number_of_measurements": len(measured_widths)}


# ============================================================
# MAIN ANALYSIS PIPELINE
# ============================================================
results = []

for filename in sorted(os.listdir(INPUT_FOLDER)):
    if not filename.lower().endswith(IMAGE_EXTENSIONS):
        continue

    print(f"\nProcessing: {filename}")
    image = cv2.imread(os.path.join(INPUT_FOLDER, filename), cv2.IMREAD_GRAYSCALE)
    if image is None:
        continue

    try:
        # Step 1: Smooth the image to reduce noise.
        blurred_image = cv2.GaussianBlur(image, (11, 11), 0)

        # Step 2: Detect the main colony using adaptive thresholding.
        colony_binary = cv2.adaptiveThreshold(blurred_image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 5)
        kernel = np.ones((3, 3), np.uint8)
        colony_binary = cv2.morphologyEx(colony_binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(colony_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        colony_contour = max(contours, key=cv2.contourArea)

        # Step 3: Create the colony mask and calculate colony geometry.
        colony_mask = np.zeros_like(image)
        cv2.drawContours(colony_mask, [colony_contour], -1, 255, -1)
        colony_area = cv2.contourArea(colony_contour)
        colony_perimeter = cv2.arcLength(colony_contour, True)
        moments = cv2.moments(colony_contour)
        center_x = int(moments["m10"] / moments["m00"]) if moments["m00"] != 0 else image.shape[1] // 2
        center_y = int(moments["m01"] / moments["m00"]) if moments["m00"] != 0 else image.shape[0] // 2

        # Step 4: Correct uneven background illumination.
        background = cv2.GaussianBlur(blurred_image, (111, 111), 0)
        enhanced_image = cv2.normalize(cv2.subtract(blurred_image, background), None, 0, 255, cv2.NORM_MINMAX)
        enhanced_image = cv2.GaussianBlur(enhanced_image, (9, 9), 0)

        # Step 5: Calculate the radial intensity profile around the colony.
        y_coordinates, x_coordinates = np.indices(enhanced_image.shape)
        radial_distance = np.sqrt((x_coordinates - center_x) ** 2 + (y_coordinates - center_y) ** 2).astype(np.int32)
        radial_mean_intensity = np.zeros(np.max(radial_distance))
        for radius in range(len(radial_mean_intensity)):
            mask = radial_distance == radius
            if np.any(mask):
                radial_mean_intensity[radius] = np.mean(enhanced_image[mask])
        radial_mean_intensity = cv2.GaussianBlur(radial_mean_intensity.reshape(-1, 1), (1, 21), 0).flatten()

        # Step 6: Estimate a threshold from the background intensity distribution.
        background_pixels = enhanced_image[colony_mask == 0]
        if len(background_pixels) == 0:
            continue
        intensity_threshold = np.percentile(background_pixels, 55) + 0.25 * (np.percentile(background_pixels, 99) - np.percentile(background_pixels, 55))

        # Step 7: Detect and clean the water-layer region.
        water_layer = np.zeros_like(enhanced_image)
        water_layer[enhanced_image >= intensity_threshold] = 255
        water_layer = cv2.subtract(water_layer, colony_mask)
        water_layer = cv2.medianBlur(water_layer, 3)
        _, labels, statistics, centroids = cv2.connectedComponentsWithStats(water_layer, connectivity=8)
        cleaned_water_layer = np.zeros_like(water_layer)
        for component in range(1, len(statistics)):
            area = statistics[component, cv2.CC_STAT_AREA]
            component_x, component_y = centroids[component]
            distance = np.sqrt((component_x - center_x) ** 2 + (component_y - center_y) ** 2)
            if area > 120 and distance < 80:
                cleaned_water_layer[labels == component] = 255
        water_layer = cv2.erode(cv2.morphologyEx(cleaned_water_layer, cv2.MORPH_CLOSE, kernel), np.ones((2, 2), np.uint8))

        # Step 8: Fill enclosed holes and remove the colony region again.
        flood_image = water_layer.copy()
        flood_mask = np.zeros((flood_image.shape[0] + 2, flood_image.shape[1] + 2), np.uint8)
        cv2.floodFill(flood_image, flood_mask, (0, 0), 255)
        water_layer = cv2.subtract(cv2.bitwise_or(water_layer, cv2.bitwise_not(flood_image)), colony_mask)
        water_layer[water_layer > 0] = 255
        water_area = np.sum(water_layer > 0)

        # Step 9: Calculate area-based thickness estimates.
        halo_area = colony_area + water_area
        water_radius = np.sqrt(water_area / np.pi)
        colony_radius = np.sqrt(colony_area / np.pi)
        area_difference = max(halo_area - colony_area, 0)
        exact_thickness = np.sqrt(halo_area / np.pi) - colony_radius
        root_thickness = np.sqrt(water_area / np.pi)
        area_perimeter_thickness = area_difference / colony_perimeter if colony_perimeter > 0 else 0

        # Step 10: Calculate distance-transform thickness.
        distance_transform = cv2.distanceTransform(water_layer, cv2.DIST_L2, 5)
        dt_values = distance_transform[distance_transform > 0]
        mean_dt = np.mean(dt_values) if len(dt_values) > 0 else 0
        max_dt = np.max(distance_transform)

        # Step 11: Calculate centerline-based thickness.
        centerline = skeletonize(water_layer > 0)
        centerline_image = cv2.cvtColor(water_layer, cv2.COLOR_GRAY2BGR)
        centerline_image[centerline] = (0, 255, 0)
        cv2.drawContours(centerline_image, [colony_contour], -1, (0, 255, 255), 2)
        centerline_dt = distance_transform[centerline]
        centerline_mean_thickness = 2 * np.mean(centerline_dt) if len(centerline_dt) > 0 else 0
        centerline_max_thickness = 2 * np.max(centerline_dt) if len(centerline_dt) > 0 else 0

        # Step 12: Draw representative distance-transform measurement lines.
        dt_line_image = cv2.cvtColor(water_layer, cv2.COLOR_GRAY2BGR)
        if max_dt > 0:
            candidate_mask = ((distance_transform >= 0.90 * max_dt).astype(np.uint8)) * 255
            candidate_contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            line_count = 0
            for candidate in candidate_contours:
                if line_count >= MAXIMUM_DT_LINES:
                    break
                moments = cv2.moments(candidate)
                if moments["m00"] == 0 or water_layer[int(moments["m01"] / moments["m00"]), int(moments["m10"] / moments["m00"])] == 0:
                    continue
                point_x, point_y = int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
                nearest_point = None
                nearest_distance = 1e9
                for angle in np.linspace(0, 2 * np.pi, 360, endpoint=False):
                    current_x, current_y, distance = float(point_x), float(point_y), 0
                    while True:
                        current_x += np.cos(angle)
                        current_y += np.sin(angle)
                        distance += 1
                        pixel_x, pixel_y = int(round(current_x)), int(round(current_y))
                        if pixel_x < 0 or pixel_x >= image.shape[1] or pixel_y < 0 or pixel_y >= image.shape[0] or water_layer[pixel_y, pixel_x] == 0:
                            if distance < nearest_distance:
                                nearest_distance, nearest_point = distance, (pixel_x, pixel_y)
                            break
                if nearest_point:
                    cv2.line(dt_line_image, (point_x, point_y), nearest_point, (0, 0, 255), 2)
                    cv2.circle(dt_line_image, (point_x, point_y), 4, (0, 255, 0), -1)
                    cv2.circle(dt_line_image, nearest_point, 3, (255, 0, 0), -1)
                    line_count += 1
        cv2.drawContours(dt_line_image, [colony_contour], -1, (0, 255, 255), 2)
        dt_line_image[centerline] = (0, 255, 0)

        # Step 13: Run tangent-based thickness measurements.
        image_name = os.path.splitext(filename)[0]
        water_contours, _ = cv2.findContours(water_layer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        water_outer_contour = max(water_contours, key=cv2.contourArea)[:, 0, :].astype(float) if water_contours else colony_contour[:, 0, :].astype(float)
        colony_inner_contour = colony_contour[:, 0, :].astype(float)
        colony_center = np.array([center_x, center_y], dtype=float)
        base_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        local_inner = measure_tangent_method(water_layer, colony_inner_contour, water_outer_contour, colony_center, base_image, image_name, LOCAL_INNER_FOLDER, "local", "inner")
        local_outer = measure_tangent_method(water_layer, water_outer_contour, colony_inner_contour, colony_center, base_image, image_name, LOCAL_OUTER_FOLDER, "local", "outer")
        radial_inner = measure_tangent_method(water_layer, colony_inner_contour, water_outer_contour, colony_center, base_image, image_name, RADIAL_INNER_FOLDER, "radial", "inner")
        radial_outer = measure_tangent_method(water_layer, water_outer_contour, colony_inner_contour, colony_center, base_image, image_name, RADIAL_OUTER_FOLDER, "radial", "outer")

        # Step 14: Create and save the water-layer overlay.
        overlay_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        overlay_image[water_layer > 0] = [255, 0, 0]
        overlay_image = cv2.addWeighted(overlay_image, 0.45, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), 0.55, 0)

        # Step 15: Save all primary result images.
        cv2.imwrite(os.path.join(ENHANCED_FOLDER, f"{image_name}.png"), enhanced_image)
        cv2.imwrite(os.path.join(WATER_FOLDER, f"{image_name}.png"), water_layer)
        cv2.imwrite(os.path.join(OVERLAY_FOLDER, f"{image_name}.png"), overlay_image)
        cv2.imwrite(os.path.join(DT_LINE_FOLDER, f"{image_name}_DT_lines.png"), dt_line_image)
        cv2.imwrite(os.path.join(CENTERLINE_FOLDER, f"{image_name}_centerline.png"), centerline_image)

        # Step 16: Save the distance-transform colormap.
        plt.figure(figsize=(8, 8))
        display_map = distance_transform.copy()
        display_map[water_layer == 0] = np.nan
        plt.imshow(display_map, cmap="jet", vmin=0, vmax=max_dt if max_dt > 0 else 1)
        plt.colorbar(label="Distance transform (pixels)")
        plt.title(f"Distance Map\nMean = {mean_dt:.2f} px | Max = {max_dt:.2f} px")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(DT_COLORMAP_FOLDER, f"{image_name}_distance_map_colormap.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # Step 17: Save the radial intensity plot.
        plt.figure(figsize=(11, 6))
        plt.plot(np.arange(len(radial_mean_intensity)) * UM_PER_PIXEL, radial_mean_intensity, linewidth=3, color="blue")
        plt.axhline(intensity_threshold, color="red", linestyle="--", label="Threshold")
        plt.axvline(colony_radius * UM_PER_PIXEL, color="green", linestyle="--", label="r")
        plt.axvline((colony_radius + area_perimeter_thickness) * UM_PER_PIXEL, color="purple", linestyle="--", label="r + dr_AP")
        plt.axvline((colony_radius + exact_thickness) * UM_PER_PIXEL, color="orange", linestyle="--", label="r + dr_exact")
        plt.axvline((colony_radius + root_thickness) * UM_PER_PIXEL, color="cyan", linestyle="--", label="r + dr_root")
        plt.xlabel("Radius (µm)")
        plt.ylabel("Intensity")
        plt.title("Radial Intensity Profile")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_FOLDER, f"{image_name}_intensity_plot.png"), dpi=300)
        plt.close()

        # Step 18: Save numerical results for the current image.
        results.append({"filename": filename, "colony_area_px": colony_area, "water_area_px": water_area, "water_radius_px": water_radius, "water_radius_um": water_radius * UM_PER_PIXEL, "halo_area_px": halo_area, "colony_perimeter_px": colony_perimeter, "dA_px": area_difference, "radius_r_px": colony_radius, "dr_exact_px": exact_thickness, "dr_root_px": root_thickness, "dr_AP_px": area_perimeter_thickness, "dr_DT_px": mean_dt, "max_DT_px": max_dt, "dr_exact_um": exact_thickness * UM_PER_PIXEL, "dr_root_um": root_thickness * UM_PER_PIXEL, "dr_AP_um": area_perimeter_thickness * UM_PER_PIXEL, "dr_DT_um": mean_dt * UM_PER_PIXEL, "max_DT_um": max_dt * UM_PER_PIXEL, "local_inner_mean_um": local_inner["mean_um"], "local_inner_median_um": local_inner["median_um"], "local_inner_max_um": local_inner["max_um"], "local_inner_measurements": local_inner["number_of_measurements"], "local_outer_mean_um": local_outer["mean_um"], "local_outer_median_um": local_outer["median_um"], "local_outer_max_um": local_outer["max_um"], "local_outer_measurements": local_outer["number_of_measurements"], "radial_inner_mean_um": radial_inner["mean_um"], "radial_inner_median_um": radial_inner["median_um"], "radial_inner_max_um": radial_inner["max_um"], "radial_inner_measurements": radial_inner["number_of_measurements"], "radial_outer_mean_um": radial_outer["mean_um"], "radial_outer_median_um": radial_outer["median_um"], "radial_outer_max_um": radial_outer["max_um"], "radial_outer_measurements": radial_outer["number_of_measurements"], "centerline_length_um": np.sum(centerline) * UM_PER_PIXEL, "centerline_mean_thickness_um": centerline_mean_thickness * UM_PER_PIXEL, "centerline_max_thickness_um": centerline_max_thickness * UM_PER_PIXEL})
        print(f"Done: {filename}")

    except Exception as error:
        print(f"Error processing {filename}: {error}")

# ============================================================
# SAVE FINAL RESULTS
# ============================================================
# Save all numerical results into one Excel file.
pd.DataFrame(results).to_excel(os.path.join(OUTPUT_FOLDER, "biofilm_thickness_pipeline.xlsx"), index=False)
print("\nAnalysis complete. Results saved in:", OUTPUT_FOLDER)
