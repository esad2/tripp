import re
def dressed(M,xml,assets):
    xml=re.sub(r'<texture type="skybox"[^>]*/>','<texture type="skybox" builtin="flat" rgb1=".0235 .0196 .0157" rgb2=".0235 .0196 .0157" width="64" height="64"/>',xml)
    xml,n=re.subn(r'(<texture name="grid"[^>]*?)rgb1="[^"]*" rgb2="[^"]*" markrgb="[^"]*"',r'\1rgb1=".075 .064 .053" rgb2=".098 .084 .070" markrgb=".20 .17 .14"',xml); assert n==1
    xml=xml.replace('<visual>','<visual><rgba haze=".0235 .0196 .0157 1"/><global offwidth="2400" offheight="2400"/><quality shadowsize="3072" offsamples="4"/>',1)
    return M.from_xml_string(xml,assets)
