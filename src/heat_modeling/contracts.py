WORLD_REQUIRED={"city_id","city","country","metric","value","unit","period","source_id","native_resolution_label","aggregation_method","evidence_status"}
VALIDATION_REQUIRED={"model","validation_scheme","fold","observed","predicted"}
def require_columns(frame,required,label="table"):
    missing=set(required)-set(frame.columns)
    if missing: raise ValueError(f"{label} missing required columns: {sorted(missing)}")
    return True
