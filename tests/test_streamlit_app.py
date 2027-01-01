"""Run locally after installing Streamlit: python -m unittest discover -s tests -p test_streamlit_app.py"""
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]

class StreamlitTests(unittest.TestCase):
    def test_all_pages_and_manual_inputs(self):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
        for page in ['Overview','Price forecasting','Historical analysis','Model performance','Explainability','About & dataset']:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, f'{page}: {app.exception}')
            self.assertFalse(app.error, f'{page}: {app.error}')
            if page=='Price forecasting':
                self.assertTrue(any('Predicted next-period price'==m.label for m in app.metric))
                initial=next(m.value for m in app.metric if m.label=='Predicted next-period price')
                app.radio(key='mode').set_value('Manual price inputs').run()
                self.assertFalse(app.exception)
                app.number_input(key='price_Carrot_0').set_value(1000.0).run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                updated=next(m.value for m in app.metric if m.label=='Predicted next-period price')
                self.assertNotEqual(initial,updated)

if __name__=='__main__': unittest.main()
