import sys,xarray as xr
ds=xr.open_dataset(sys.argv[1]); print(ds)
print("\nDATA VARIABLES")
for n in ds.data_vars: print(n,ds[n].dims,ds[n].shape,ds[n].attrs)
print("\nCOORDINATES")
for n in ds.coords:
    c=ds[n]
    try: print(n,"min=",c.min().item(),"max=",c.max().item(),"attrs=",c.attrs)
    except Exception: print(n,c.attrs)
