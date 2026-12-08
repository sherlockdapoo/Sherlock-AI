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


 def test_shards_preserve_complete_conversation_boundaries_and_checksums(self):
  import hashlib, tempfile
  sample=[
   ('oasst1','OpenAssistant/oasst1','Apache-2.0','train','a','Hello there','Hi, how can I help?',1.0),
   ('oasst2','OpenAssistant/oasst2','Apache-2.0','train','b','What did you do today?','I went for a walk.',1.0),
   ('prosocial','allenai/prosocial-dialog','CC-BY-4.0','validation','c','How are you feeling?','Pretty good, thanks.',1.0)]
  with tempfile.TemporaryDirectory() as tmp, patch.object(mod,'OUT',Path(tmp)), patch.object(mod,'SHARD_MAX_BYTES',80):
   shards=mod.write('train',sample)
   self.assertEqual(sum(x['examples'] for x in shards),len(sample))
   rebuilt=b''
   for shard in shards:
    payload=(Path(tmp)/shard['path']).read_bytes()
    self.assertEqual(len(payload),shard['bytes'])
    self.assertEqual(hashlib.sha256(payload).hexdigest(),shard['sha256'])
    self.assertLessEqual(len(payload),80)
    self.assertTrue(payload.endswith(b'\\n\\n'))
    rebuilt+=payload
   self.assertEqual(rebuilt.decode('utf-8'),''.join(f'user: {x[5]}\\nsherlock: {x[6]}\\n\\n' for x in sample))
   provenance=(Path(tmp)/'train.provenance.jsonl').read_text(encoding='utf-8').splitlines()
   self.assertEqual(len(provenance),len(sample))

if __name__=='__main__': unittest.main(verbosity=2)
