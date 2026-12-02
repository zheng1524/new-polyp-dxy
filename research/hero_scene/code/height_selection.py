"""Exact maximum over vertices referenced by trusted triangles, in millimetres."""
import numpy as np

def measure(V,F,plane):
 V=np.asarray(V,float);F=np.asarray(F,int);p=np.asarray(plane,float)
 if p.shape!=(4,) or not np.isfinite(p).all() or np.linalg.norm(p[:3])<1e-10:raise ValueError('INVALID_BASE_PLANE')
 p=p/np.linalg.norm(p[:3]);used=np.unique(F)
 if not len(used) or not np.isfinite(V[used]).all():raise ValueError('EMPTY_OR_NONFINITE_TRUSTED_SURFACE')
 h=V[used]@p[:3]+p[3];i=int(used[np.argmax(h)]);maximum=float(np.max(h))
 return dict(height_mm=maximum,vertex_id=i,point_mm=V[i].tolist(),foot_mm=(V[i]-maximum*p[:3]).tolist(),plane=p.tolist(),vertex_p99_height_mm=float(np.percentile(h,99)),below_base_vertex_fraction=float(np.mean(h<0)))

def select_height(heights,gap_mm=.3,minority_fraction=.01):
 """Exclude only small isolated 1-D height components, with a global removal cap."""
 values=np.asarray(heights,float)
 if values.ndim!=1 or not len(values) or not np.isfinite(values).all():raise ValueError('INVALID_HEIGHT_SAMPLES')
 if gap_mm<=0 or not 0<minority_fraction<.5:raise ValueError('INVALID_DISTRIBUTION_POLICY')
 order=np.argsort(values,kind='stable');h=values[order];N=len(h);gaps=np.diff(h)
 bounds=np.r_[0,np.flatnonzero(gaps>gap_mm)+1,N];counts=np.diff(bounds)
 small=counts<=minority_fraction*N;candidate_N=int(counts[small].sum())
 accepted=bool(candidate_N and candidate_N<=minority_fraction*N and (~small).any())
 status='REMOVED_SPARSE_ISOLATED_COMPONENTS' if accepted else ('SMALL_COMPONENT_TOTAL_EXCEEDS_CAP' if candidate_N else 'NO_SPARSE_ISOLATED_COMPONENT')
 keep=np.ones(N,bool);components=[]
 for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
  removed=bool(accepted and small[i])
  if removed:keep[a:b]=False
  components.append(dict(component_id=i,point_N=int(b-a),fraction=float((b-a)/N),min_height_mm=float(h[a]),max_height_mm=float(h[b-1]),gap_below_mm=float(h[a]-h[a-1]) if a else None,gap_above_mm=float(h[b]-h[b-1]) if b<N else None,excluded=removed))
 kept=h[keep];removed_indices=order[~keep];last=int(order[np.flatnonzero(keep)[-1]])
 return dict(height_mm=float(kept[-1]-kept[0]),raw_span_mm=float(h[-1]-h[0]),raw_min_height_mm=float(h[0]),retained_max_height_mm=float(kept[-1]),below_base_point_N=int(np.sum(values<0)),retained_below_base_point_N=int(np.sum(kept<0)),lower_point_index=int(order[np.flatnonzero(keep)[0]]),raw_max_height_mm=float(h[-1]),p99_height_mm=float(np.percentile(h,99)),distribution_gap_mm=float(gaps.max()) if len(gaps) else 0.,point_N=N,removed_point_N=len(removed_indices),retained_point_N=len(kept),removed_fraction=float(len(removed_indices)/N),removed_indices=removed_indices,final_point_index=last,retained_min_height_mm=float(kept[0]),retained_mean_height_mm=float(kept.mean()),retained_std_height_mm=float(kept.std()),retained_quantiles_mm={str(q):float(np.percentile(kept,q)) for q in [1,5,25,50,75,95,99]},components=components,gap_threshold_mm=gap_mm,minority_fraction_cap=minority_fraction,filter_status=status,height_method='SPAN_AFTER_SPARSE_CLUSTER_FILTER' if accepted else 'SPAN_NO_SPARSE_OUTLIER')
