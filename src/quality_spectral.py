'''Native spectral calculations from the verified full-release analysis.'''
from pathlib import Path
from types import SimpleNamespace
import argparse
import numpy as np
import pandas as pd
import snr_original as orig
import quality_iq as other
N=256000;FS=1024000.;DF=FS/N
freq=np.fft.fftshift(np.fft.fftfreq(N,1/FS))
def process(r):
 # Native FFT, peak, windows and noise formulas retained from pilot analyze().
 path=Path(r.filepath);h=other.file_sha256(path)
 x=np.load(path,allow_pickle=False)
 assert x.shape==(N,) and x.dtype==np.complex64 and np.isfinite(x).all()
 x=x.astype(np.complex128)
 power=abs(np.fft.fftshift(np.fft.fft(x)))**2/N**2
 search=np.flatnonzero(abs(freq-150000)<=2000);k=int(search[np.argmax(power[search])])
 ft=orig.parabolic_frequency(freq,power,k);mask=abs(freq-ft)<=1000
 p0=float(sum(power[mask]));noise=power[~mask];med=float(np.median(noise));avg=float(np.mean(noise))
 pn=N*med;snr=10*np.log10(p0/pn)
 ref=orig.compute_snr(x)
 check2=other.analyze_iq(path,r.geometry,{'acquisition_id':r.acquisition_id,'label':r.label,'channel':r.channel},freq)
 assert abs(snr-ref['snr_db_exact'])<1e-10 and abs(snr-check2['snr_db_exact'])<1e-10
 mean_power=float(np.mean(abs(x)**2));spectral_power=float(sum(power));perr=abs(spectral_power-mean_power)/mean_power
 assert perr<1e-12
 rec={'geometry':r.geometry,'acquisition_id':r.acquisition_id,'filename':r.filename,'channel':r.channel,'label':r.label,'angle_deg':r.angle_deg,
 'tone_freq_original_hz':ft,'fractional_bin_original':(ft-freq[k])/DF,'tone_power_1khz':p0,'n_tone_bins':int(mask.sum()),'n_noise_bins':int((~mask).sum()),
 'noise_bin_median':med,'noise_bin_mean':avg,'noise_fullband_median':pn,'noise_fullband_median_ln2':pn/np.log(2),'noise_fullband_mean':N*avg,
 'snr_original_db':snr,'snr_median_ln2_db':10*np.log10(p0/(pn/np.log(2))),'snr_mean_db':10*np.log10(p0/(N*avg)),
 'mean_over_corrected_median':avg/(med/np.log(2)),'parseval_relative_error':perr,'time_mean_power':mean_power,'spectral_total_power':spectral_power,
 'difference_original_script_db':snr-ref['snr_db_exact'],'difference_metricas_script_db':snr-check2['snr_db_exact']}
 wide=[]
 for K in [3,5,11]:
  inds=np.arange(k-K//2,k+K//2+1);pk=float(power[inds].sum())
  for key,value in {'power':pk,'fraction':pk/p0,'delta_db':10*np.log10(pk/p0),'snr_same_noise_db':10*np.log10(pk/pn),'outside_fraction':1-pk/p0}.items():rec[f'bins{K}_{key}']=value
  for estimator,den in [('median',pn),('median_ln2',pn/np.log(2)),('mean',N*avg)]:
   wide.append({'geometry':r.geometry,'filename':r.filename,'acquisition_id':r.acquisition_id,'window':f'{K}_bins','noise_estimator':estimator,'tone_power':pk,'noise_power_fullband':den,'snr_db':10*np.log10(pk/den),'fraction_vs_1khz':pk/p0,'delta_vs_1khz_same_noise_db':10*np.log10(pk/p0)})
 for estimator,den in [('median',pn),('median_ln2',pn/np.log(2)),('mean',N*avg)]:
  wide.append({'geometry':r.geometry,'filename':r.filename,'acquisition_id':r.acquisition_id,'window':'1khz','noise_estimator':estimator,'tone_power':p0,'noise_power_fullband':den,'snr_db':10*np.log10(p0/den),'fraction_vs_1khz':1.,'delta_vs_1khz_same_noise_db':0.})
 assert rec['bins3_power']<=rec['bins5_power']<=rec['bins11_power']<=p0
 assert abs(rec['snr_median_ln2_db']-snr-10*np.log10(np.log(2)))<1e-12
 after=other.file_sha256(path);assert after==h
 return rec,wide,{'filepath':str(path),'sha256_before':h,'sha256_after':after}
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--data-root',type=Path,required=True)
 ap.add_argument('--inventory',type=Path,required=True)
 ap.add_argument('--output-dir',type=Path,required=True)
 ap.add_argument('--check-only',action='store_true')
 args=ap.parse_args()
 entries=other.read_final_inventory(args.data_root.resolve(),args.inventory)
 if args.check_only:
  print('Validated inventory: 3800 IQ, 950 complete acquisitions');return
 if args.output_dir.exists() and any(args.output_dir.iterdir()):raise FileExistsError('Use a new output directory')
 args.output_dir.mkdir(parents=True,exist_ok=True)
 lookup=pd.read_csv(args.inventory).set_index(['geometry','filename'])
 rows=[];wide=[];hashes=[]
 for i,(g,path,meta) in enumerate(entries,1):
  r=SimpleNamespace(filepath=path,geometry=g,acquisition_id=g+'_'+meta['acquisition_id'],filename=path.name,channel=meta['channel'],label=meta['label'],angle_deg=float(lookup.loc[(g,path.name),'angle_deg']))
  row,w,h=process(r);rows.append(row);wide.extend(w);h['filepath']=(Path(other.GEOMETRIES[g][0])/'IQ_samps'/path.name).as_posix();hashes.append(h)
  if i%100==0:print(i,'/3800',flush=True)
 d=pd.DataFrame(rows);w=pd.DataFrame(wide)
 for name,frame in [('metrics_iq.csv',d),('windows_noise.csv',w),('iq_integrity.csv',pd.DataFrame(hashes))]:frame.to_csv(args.output_dir/name,index=False,float_format='%.17g')
 w.groupby(['geometry','window','noise_estimator']).snr_db.agg(count='size',mean='mean',median='median',p10=lambda x:x.quantile(.1),p90=lambda x:x.quantile(.9)).to_csv(args.output_dir/'snr_summary.csv')
 d.groupby('geometry').median(numeric_only=True).to_csv(args.output_dir/'median_metrics.csv')
 print('Complete: 3800 IQ, 950 acquisitions; Parseval checked.')
if __name__=='__main__':main()
