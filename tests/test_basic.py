import importlib.util
from pathlib import Path
from types import SimpleNamespace
import subprocess,sys,tempfile,unittest,os
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
def load(name):
 p=ROOT/'src'/name
 spec=importlib.util.spec_from_file_location('m_'+p.stem,p)
 m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
class BasicTests(unittest.TestCase):
 def test_help_all_scripts(self):
  for p in sorted((ROOT/'src').glob('*.py')):
   with self.subTest(script=p.name):
    result=subprocess.run([sys.executable,'-B',str(p),'--help'],capture_output=True,text=True)
    self.assertEqual(result.returncode,0,result.stderr)
    self.assertIn('usage:',result.stdout.lower())
 def test_covariance_and_features(self):
  c=load('2_generate_covariance.py');rf=load('4_train_rf_regression.py')
  rng=np.random.default_rng(42);x=rng.normal(size=(4,2500))+1j*rng.normal(size=(4,2500))
  cov=c.covariance_from_window(x,np.dtype('complex128'))
  np.testing.assert_allclose(cov,x@x.conj().T/2500,atol=1e-14)
  f=rf.features_corr_phase_auto(cov,None)
  self.assertEqual(f.shape,(12,));self.assertEqual(f.dtype,np.float32)
  cor=cov/np.sqrt(np.outer(cov.diagonal().real,cov.diagonal().real))
  z=cor[np.triu_indices(4,1)];z=z*np.exp(-1j*np.angle(z[np.argmax(abs(z))]))
  np.testing.assert_allclose(f,np.r_[z.real,z.imag].astype('float32'),rtol=0,atol=0)
 def test_group_splits(self):
  m=load('3_create_group_splits.py')
  rows=[dict(acquisition_id=f'A{a}_{i}',angle_deg=a,label=f'L{a}',timestamp=str(i)) for a in [45.,90.,135.] for i in range(30)]
  d=pd.DataFrame(rows);s=m.split_acquisitions(d,'angle_deg',.7,.15,.15,42)
  self.assertEqual(len(s),90);self.assertEqual(s.acquisition_id.nunique(),90)
  sets=[set(s[s.split==n].acquisition_id) for n in ['train','validation','test']]
  self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
  bad=pd.DataFrame({'acquisition_id':['a','a'],'split':['train','test']})
  with self.assertRaises(RuntimeError):m.verify_no_group_leakage(bad)
 def test_music_three_geometries(self):
  for script in ['6_plot_rfreg_music_60_120.py','7_plot_rfreg_music_three_angles.py']:
   m=load(script)
   for g,pos in m.POSITIONS_LAMBDA.items():
    a=m.steering_matrix(np.array([63.5]),pos)[:,0]
    cov=np.outer(a,a.conj())+.001*np.eye(4)
    spec=m.music_spectrum(cov,m.steering_matrix(m.SCAN_ANGLES,pos))
    self.assertTrue(np.isfinite(spec).all())
    self.assertEqual(m.SCAN_ANGLES[np.argmax(spec)],63.5)
 def test_quality_spectral_synthetic(self):
  m=load('quality_spectral.py')
  rng=np.random.default_rng(42);n=np.arange(256000)
  x=(.1*np.exp(2j*np.pi*150001.3*n/1024000)+.001*(rng.normal(size=len(n))+1j*rng.normal(size=len(n)))).astype('complex64')
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'IQ_ch0_20250101_120000_C4.npy';np.save(path,x)
   r=SimpleNamespace(filepath=path,geometry='COPRIME',acquisition_id='synthetic',filename=path.name,channel=0,label='C4',angle_deg=90.)
   rec,w,h=m.process(r)
   self.assertEqual(len(w),12);self.assertLess(rec['parseval_relative_error'],1e-12)
   self.assertAlmostEqual(rec['snr_median_ln2_db']-rec['snr_original_db'],10*np.log10(np.log(2)),places=11)
   self.assertLessEqual(rec['bins3_power'],rec['bins11_power'])
   self.assertEqual(h['sha256_before'],h['sha256_after'])
 def test_invalid_inventory_rejected(self):
  m=load('quality_iq.py')
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'empty.csv';path.write_text('geometry,filename\n')
   with self.assertRaises(ValueError):m.read_final_inventory(Path(td),path)
if __name__=='__main__':unittest.main()

