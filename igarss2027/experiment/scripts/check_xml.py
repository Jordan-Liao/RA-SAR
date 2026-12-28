"""Independent XML spot check of the archive, including boundary and group geometry."""
import csv
from collections import defaultdict
import xml.etree.ElementTree as ET

import numpy as np

from audit import RUN, SOURCE, write

with (RUN/'split.csv').open() as f:
    rows=list(csv.DictReader(f))
groups=defaultdict(list)
for row in rows:
    groups[row['acquisition']].append(row)
rng=np.random.default_rng(20270111)
edge=[]
for group,v in sorted(groups.items()):
    for i in rng.choice(len(v),size=4,replace=False):
        row=v[i]
        xml=ET.parse((SOURCE/row['tif']).with_suffix('.xml')).getroot()
        dep=int(round(float(xml.findtext('sensor/depression_angle').removesuffix('°'))))
        az=int(round(float(xml.findtext('sensor/target_azimuth_angle').removesuffix('°'))))
        b=[int(xml.findtext('object/'+k)) for k in ('xmin','ymin','xmax','ymax')]
        clipped=np.clip(b,0,128).tolist()
        assert clipped==[int(x) for x in row['box'][1:-1].split(',')], (row['tif'], b, row['box'])
        assert row['scene']==xml.findtext('scene/scene_name')
        assert row['class_name']==xml.findtext('object/type')
        assert row['polarization']==xml.findtext('sensor/polarization')
        assert row['band']==xml.findtext('sensor/band')
        assert dep==int(row['depression']) and az==int(row['azimuth'])
        assert int(xml.findtext('image/depth'))==1
        if max(b)>=127 or min(b)<=0:
            edge.append({'id':row['tif'],'box':b})
write('independent_xml_audit.json',{'groups_verified':len(groups),'xmls_verified':4*len(groups),
       'border_examples':edge,'coordinate_policy':'P2 stores XML coordinates clipped to [0,128]. A right/bottom value of 128 is an image boundary. Endpoint convention sensitivity uses both visible clipped half-open and inclusive boxes with clamping at 128; inclusive union protects conservatively.'})
