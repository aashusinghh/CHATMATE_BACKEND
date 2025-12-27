from typing_extensions import Annotated, TypedDict
from typing import List
import operator

class QueryState(TypedDict):
    messages: Annotated[List[str], operator.add]
    
    