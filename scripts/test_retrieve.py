import sys
import asyncio
from pathlib import Path

# Ensure workspace root is on sys.path so imports find project modules
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend import lifespan, FastAPI, retrieve_tag_and_scores

async def main():
    async with lifespan(FastAPI()):
        # Test "hi"
        tag, score, debug = retrieve_tag_and_scores(query='hi', k=3, clf=None, vect=None)
        print('hi -> tag:', tag, 'score:', score)
        
        # Test "headache"
        tag2, score2, debug2 = retrieve_tag_and_scores(query='headache', k=3, clf=None, vect=None)
        print('headache -> tag:', tag2, 'score:', score2)
        print('debug top:', debug2[:1])

        # Test "fever"
        tag3, score3, debug3 = retrieve_tag_and_scores(query='I have fever', k=3, clf=None, vect=None)
        print('I have fever -> tag:', tag3, 'score:', score3)

        # Test "cough"
        tag4, score4, debug4 = retrieve_tag_and_scores(query='I have cough', k=3, clf=None, vect=None)
        print('I have cough -> tag:', tag4, 'score:', score4)

        # Test "depression"
        tag5, score5, debug5 = retrieve_tag_and_scores(query='I am feeling depressed', k=3, clf=None, vect=None)
        print('I am feeling depressed -> tag:', tag5, 'score:', score5)

        # Test unknown
        tag6, score6, debug6 = retrieve_tag_and_scores(query='What is quantum physics?', k=3, clf=None, vect=None)
        print('What is quantum physics? -> tag:', tag6, 'score:', score6)

asyncio.run(main())
