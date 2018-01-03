| API | Explanation |
| :-- | :-- |
| [```hcl.var([name, dtype])```](#var) | Create a variable with specified name and data type |
| ```hcl.placeholder(shape[, name, dtype])``` | Create a placeholder with specified shape, name, and data type |
| ```hcl.compute(shape, fcompute[, name])``` | A map function that executes fcompute |

#### <a name="var">```hcl.var(name = "var", dtype = "int32")```</a>
Create a variable with the specified name and data type. The default datatype is int32.