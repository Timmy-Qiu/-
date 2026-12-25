"""Public statutes cannot establish private historical facts."""
import re
CASE=re.compile('本案|我(?!国)[的方们这]?|具体案件|该案|本次|此次|这次|这笔|本人|个案|这份|上述|当事人|本合同|这起|具体哪|这次|实际')
EVENT=re.compile('签收|收件|送达|登记|受理|收据|收到|到达|回执|提交|立案|开庭|支付|转账|通知|付款|邮寄|履行|出具|办理|下达|签订|签署|备案|离职|入职|申请|审批|盖章|提交|结案|报案|发出|送交|寄出|邮戳|签字|判决|签发|缴纳|交付|生效')
FACT=re.compile('几[日号点时月]|何时|哪一?天|日期|时间|年月日|什么时候|具体.{0,4}日|是否已|有无实际|有没有|具体是|几时|何日|哪年|哪月|哪日|哪号|哪一天|谁签|是否收到')
NORM=re.compile('应当|应该|依法应|法定|期限|多少天内|如何认定|怎样认定|如何确定|如何计算|何时起算|何时起|哪条|什么规定|依据哪|有权|可否|能否|最迟|有效期|视为|推定|规定的|法律上|一般|多长时间|如何处理')
def factual(q):
 last=re.split(r'[。！？!?；;\n]',q.strip().rstrip('。！？!?；;'))[-1]
 if NORM.search(last):return False
 if not (CASE.search(q) and EVENT.search(q) and FACT.search(last)):return False
 return bool(re.search(r'实际|已经|具体|哪天|回执|签收|本人|本案|这次|我[的方们这]|该案|这份|本次|此次|本合同|上述|个案|这起|这笔',q))
def output(q,pred):
 if factual(q):return '资料不足'
 if pred.strip().strip('。')=='资料不足':return '资料不足'
 return pred.strip()
