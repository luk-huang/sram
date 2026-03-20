import phidl.geometry as pg
from phidl import Device, set_quickplot_options

INPUT_GDS = "ITO-TFT-NiAu-3msk-v2.gds"       
OUTPUT_GDS = "ITO-TFT-NiAu-4msk1chp-v1.gds"

TARGET_LAYER = 3     
NEW_LAYER = 5       
SHRINK_AMOUNT = 5.0   
CROP_LIMIT = 5000     

def process_chip():
    print(f"Loading {INPUT_GDS}...")
    D_orig = pg.import_gds(INPUT_GDS, 'top')
    
    # Create a new blank Device for the final result
    D_final = Device('PROCESSED_CHIP')

    # 1. Create the Clipping Mask
    # A rectangle covering from -5000 to +5000 (width = 10000)
    width = CROP_LIMIT * 2
    D_mask = pg.rectangle(size=(width, width))
    D_mask.center = (0, 0) # Center the mask at (0,0)

    # Get all layers present in the file
    # D_orig.layers returns a set of tuples: {(layer, datatype), ...}
    all_layers = D_orig.layers
    print(f"Found layers: {all_layers}")

    # 2. Loop through every layer
    for layer_tuple in all_layers:
        layer_id = layer_tuple # Get the main layer number
        
        # A. Extract the current layer
        D_temp = pg.extract(D_orig, layers=[layer_tuple])
        
        # B. Clip (Boolean AND)
        # This applies to ALL layers
        D_clipped = pg.boolean(D_temp, D_mask, operation='and')

        # Skip if the layer is empty after clipping
        if len(D_clipped.polygons) == 0:
            continue

        # C. Conditional Shrink
        # Only shrink if this is the target layer
        
        print(f"Layer {layer_id}: Clipping only...")
        D_processed = D_clipped
        # D. Restore original layer ID and add to final device
        # The offset/boolean operations might reset layer numbers, so we fix them here
        flat_polys = D_processed.flatten()
        for polygon in flat_polys.polygons:
            polygon.layers = [layer_id] 
        
        D_final.add(flat_polys)

        if layer_id == TARGET_LAYER:
            print(f"Layer {layer_id}: Clipping AND Shrinking by {SHRINK_AMOUNT}um...")
            # Perform the shrink
            D_processed1 = pg.offset(D_clipped, distance=-SHRINK_AMOUNT, precision=1e-4)
            # D. Restore original layer ID and add to final device
            # The offset/boolean operations might reset layer numbers, so we fix them here
            flat_polys1 = D_processed1.flatten()
            for polygon in flat_polys1.polygons:
                polygon.layers = [NEW_LAYER]

            D_final.add(flat_polys1)

    # 3. Save
    D_final.write_gds(OUTPUT_GDS)
    print(f"Done! Saved to {OUTPUT_GDS}")

if __name__ == "__main__":
    process_chip()