from pathlib import Path
import pandas as pd
import pytest
from src.data.prepare import ROOT,generate_pairs,validate_pairs,split_products,describe,conflicting_colors

@pytest.fixture
def products():
 path=ROOT/'data/processed/products.csv'
 if not path.exists():pytest.skip('Prepare real dataset first')
 return pd.read_csv(path,dtype={'product_id':str})

@pytest.fixture
def pairs():
 paths=[ROOT/f'data/processed/{s}.csv' for s in ['train','validation','test']]
 if not all(p.exists() for p in paths):pytest.skip('Prepare real dataset first')
 return pd.concat([pd.read_csv(p,dtype={'product_id':str,'source_product_id':str},keep_default_na=False) for p in paths],ignore_index=True)

def test_product_and_duplicate_splits_are_disjoint(products):
 assert products.groupby('product_id').split.nunique().max()==1
 assert products.groupby('duplicate_group').split.nunique().max()==1
 assert set(products.split)=={'train','validation','test'}

def test_real_pair_audit(products,pairs):
 assert validate_pairs(products,pairs)['passed']

def test_labels_and_unique_pair_ids(pairs):
 assert pairs.pair_id.is_unique
 assert set(pairs.label)=={0,1}
 assert (pairs.label==(pairs.negative_type=='positive').astype(int)).all()

def test_hard_changes_exactly_one_visible_field(products,pairs):
 products=products.set_index('product_id')
 for _,row in pairs[pairs.negative_type=='hard'].iterrows():
  p=products.loc[row.product_id].to_dict();counter=dict(p)
  assert row.changed_attribute in {'baseColour','articleType'}
  assert row.original_attribute!=row.modified_attribute
  counter[row.changed_attribute]=row.modified_attribute
  assert row.text==describe(counter,row.template_id)
  assert sum(p[k]!=counter[k] for k in ['baseColour','articleType'])==1

def test_donors_remain_in_same_split(products,pairs):
 splits=products.set_index('product_id').split
 assert (pairs.source_product_id.map(splits).to_numpy()==pairs.split.to_numpy()).all()

def test_generation_is_deterministic(products):
 pd.testing.assert_frame_equal(generate_pairs(products,42),generate_pairs(products,42))

def test_balanced_text_templates(pairs):
 cross=pd.crosstab(pairs.label,pairs.template_id)
 
 for _,counts in cross.iterrows():assert abs(counts[0]-counts[1])/counts.sum()<.03

def test_validation_rejects_bad_label(products,pairs):
 broken=pairs.copy();broken.loc[broken.index[0],'label']=1-int(broken.iloc[0].label)
 with pytest.raises(ValueError,match='incorrect binary label'):validate_pairs(products,broken)

def test_quarantined_visual_metadata(products):
 assert not {'42402','18551'}&set(products.product_id)


def test_close_shades_are_not_hard_color_negatives():
 for a,b in [('Blue','Navy Blue'),('Red','Pink'),('Brown','Beige'),('Black','Grey'),('Blue','Purple')]:
  assert not conflicting_colors(a,b)
  assert not conflicting_colors(b,a)
 assert conflicting_colors('Black','White')
 assert conflicting_colors('Blue','Red')

def test_hard_metadata_must_match_donor(products,pairs):
 broken=pairs.copy();idx=broken[broken.negative_type=='hard'].index[0]
 broken.loc[idx,'original_attribute']='unrelated'
 with pytest.raises(ValueError,match='metadata'):validate_pairs(products,broken)
