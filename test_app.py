from app import app, DEFAULT, predict, page, submit
from features import engineer
import pandas as pd

def main():
    result=predict(DEFAULT); assert 0<=result['score']<=1
    assert result['action'] in ['Additional appraisal recommended','Standard review']
    assert 'Estimated high-value probability' in submit(DEFAULT)
    assert 'Input error' in submit({**DEFAULT,'carat':'-1'})
    assert predict({**DEFAULT,'x':''})['warnings']
    assert 'price' not in engineer(pd.DataFrame([DEFAULT])).columns
    if app is not None:
        client=app.test_client(); assert client.get('/').status_code==200; assert b'Estimated high-value probability' in client.post('/',data=DEFAULT).data
        print('Flask route tests passed')
    else: print('Flask unavailable; shared application logic and HTML tests passed')
    print(result)
if __name__=='__main__': main()
