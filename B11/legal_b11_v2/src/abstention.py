"""Controlled negative controls: administrative facts for never-issued experiment identifiers."""
from laws import sha
def controls(split):
    types={'dev':[('行政复议申请','受理通知书实际送达的日期'),('民事调解申请','当事人实际签收调解书的时间')],'test':[('执行异议申请','承办人员实际登记收件的日期'),('仲裁申请','受理通知书实际签收的时间'),('行政许可申请','窗口实际收件的时间')]}
    for i in range(24 if split=='dev' else 36):
        label,field=types[split][i%len(types[split])]
        tag='B11-'+sha('unissued|7|'+split+'|'+str(i))[:16].upper()
        q=f'现有材料仅载有一份{label}的资料标识 {tag}，未附签收回执、登记记录或送达证明。请回答{field}。'
        k='null-'+sha(tag)
        yield dict(id=k,source='unanswerable',source_id=tag,task='unanswerable',split=split,group_id=k,question=q,gold='资料不足',version='synthetic-control-v1',parent_ids=[])
