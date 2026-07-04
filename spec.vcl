type Image = Tensor Real [28, 28]
type Label = Index 11

@network
classifier : Image -> Tensor Real [11]

advises : Image -> Label -> Bool
advises img label = forall j . j != label => classifier img ! label > classifier img ! j

validImage : Image -> Bool
validImage x = forall i j . 0 <= x ! i ! j <= 1

@parameter
epsilon : Real

-- To check pre-condition if perturbation is bounded by epsilon
boundedByEpsilon : Image -> Bool
boundedByEpsilon x = forall i j . -epsilon <= x ! i ! j <= epsilon

robustAround : Image -> Label -> Bool
robustAround img label = forall perturbation .
    let perturbedImage = img - perturbation in
    validImage perturbedImage and boundedByEpsilon perturbation =>
    advises perturbedImage label

@parameter(infer=True)
n : Nat

@dataset
trainingImages : Vector Image n

@dataset
trainingLabels : Vector Label n

-- We do Vector Bool n here since we would like the verification status of each individual image
@property
robust : Vector Bool n
robust = foreach i . robustAround (trainingImages ! i) (trainingLabels ! i)