"""Safe CLI review instead of the former personal-health input dashboard."""
import json
from research import evaluate

if __name__=="__main__":
    print(json.dumps(evaluate(),sort_keys=True,indent=2))
