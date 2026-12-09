import Init
namespace MaizeFormal
inductive Grade where
  | c1 | c2 | c3
  deriving DecidableEq, Repr
end MaizeFormal
