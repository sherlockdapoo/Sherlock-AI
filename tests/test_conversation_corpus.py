import importlib.util, sys, types, unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

d=types.ModuleType('datasets'); d.load_dataset=lambda *a,**k: None
h=types.ModuleType('huggingface_hub'); h.HfApi=object
sys.modules.setdefault('datasets',d); sys.modules.setdefault('huggingface_hub',h)
p=Path(__file__).resolve().parents[1]/'scripts'/'build_conversation_corpus.py'
spec=importlib.util.spec_from_file_location('corpus_builder',p)
mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)

class CorpusTests(unittest.TestCase):
 def test_math_removed(self):
  self.assertEqual(mod.reject('Can you calculate this?','Sure'),'math_content')
  self.assertEqual(mod.reject('Hello','The percentage is 20 percent'),'math_content')
 def test_personal_and_unsuitable_content_removed(self):
  self.assertEqual(mod.reject('Contact me at person@example.com','Okay'),'possible_personal_data_or_link')
  self.assertEqual(mod.reject('Hello','This contains violence.'),'unsuitable_content')
 def test_normal_conversation_kept(self):
  self.assertIsNone(mod.reject('How was your weekend?','It was relaxing, thanks for asking.'))
 def test_oasst_tree_reconstruction(self):
  sample=[
   {'message_id':'u1','parent_id':None,'text':'Hi, how are you?','role':'prompter','lang':'en'},
   {'message_id':'a1','parent_id':'u1','text':"I'm doing well, thanks!",'role':'assistant','lang':'en'}]
  with patch.object(mod,'rows',return_value=iter(sample)):
   audit=Counter(); out=mod.oasst('oasst1','train','revision',audit)
  self.assertEqual(len(out),1); self.assertIn('Hi, how are you?',out[0][5])
  self.assertEqual(out[0][6],"I'm doing well, thanks!")
 def test_split_is_deterministic(self):
  self.assertEqual(mod.split_for('same-chat'),mod.split_for('same-chat'))

if __name__=='__main__': unittest.main(verbosity=2)
