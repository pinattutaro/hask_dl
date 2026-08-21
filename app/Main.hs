{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE TypeSynonymInstances #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE InstanceSigs #-}
{-# LANGUAGE FunctionalDependencies #-}
{-# LANGUAGE OverloadedStrings #-}
{-# LANGUAGE DeriveGeneric #-}

module Main where

import Data.List (elemIndex, transpose, nub, sortBy)
import Data.Char (toLower)
import Debug.Trace (trace)
import Text.Printf (printf)
import System.Random (randomRIO)
import System.IO (hFlush, stdout)
import System.Directory (doesFileExist)
import Data.Aeson
import qualified Data.ByteString.Char8 as BS
import qualified Data.ByteString.Lazy as BSL
import GHC.Generics (Generic)

type Matrix = [[Double]]
type Network = [Layer]

data Activator = Activator {
    activatorName :: String,
    function :: Matrix -> Matrix,
    derivative :: Matrix -> Matrix
}

data Layer = Layer {
    weight :: Matrix,
    bias :: Matrix,
    activator :: Activator
}

data MnistImage = MnistImage {
    label :: Int,
    image :: [[Int]]
} deriving (Show)

data Output = Output {
    oWeight :: Matrix,
    oBias :: Matrix
} deriving (Show)

data SerializedLayer = SerializedLayer {
    slWeight :: Matrix,
    slBias :: Matrix,
    slActivator :: String
} deriving (Show, Generic)

instance ToJSON SerializedLayer
instance FromJSON SerializedLayer

toSerializedLayer :: Layer -> SerializedLayer
toSerializedLayer (Layer w b act) = SerializedLayer w b (activatorName act)

fromSerializedLayer :: SerializedLayer -> Layer
fromSerializedLayer (SerializedLayer w b n) = Layer w b (activatorByName n)

saveNetwork :: FilePath -> Network -> IO ()
saveNetwork path net = BSL.writeFile path (encode (map toSerializedLayer net))

loadNetwork :: FilePath -> IO Network
loadNetwork path = do
    content <- BSL.readFile path
    case decode content of
        Just serialized -> return (map fromSerializedLayer serialized)
        Nothing -> error ("loadNetwork: failed to parse " ++ path)

instance FromJSON MnistImage where
    parseJSON = withObject "MnistImage" $ \v -> MnistImage
        <$> v .: "label"
        <*> v .: "image"


type Supervisor = (Matrix, Matrix)

type Loss = Matrix -> Matrix -> Double

class MatrixMultipliable a b c | a b -> c where
    (#*) :: a -> b -> c

instance MatrixMultipliable Matrix Matrix Matrix where
    (#*) :: Matrix -> Matrix -> Matrix
    (#*) a b = map (\row -> map (sum . zipWith (*) row) (transpose b)) a

instance MatrixMultipliable Double Matrix Matrix where
    (#*) :: Double -> Matrix -> Matrix
    k #* m = map (map (k *)) m

instance MatrixMultipliable Matrix Double Matrix where
    (#*) :: Matrix -> Double -> Matrix
    m #* k = map (map (k *)) m


(#+) :: Matrix -> Matrix -> Matrix
(#+) = zipWith (zipWith (+))

(#-) :: Matrix -> Matrix -> Matrix
(#-) = zipWith (zipWith (-))

t :: Matrix -> Matrix
t = transpose

--hadamard
(@) :: Matrix -> Matrix -> Matrix
a @ b = zipWith (zipWith (*)) a b

--outer product
(><) :: Matrix -> Matrix -> Matrix
a >< b = let a' = m2v a; b' = m2v b in map (\x -> map (*x) b') a'

v2m :: [Double] -> Matrix
v2m = map (:[])

m2v :: Matrix -> [Double]
m2v = concat

toward :: Matrix -> Network -> Matrix
toward input [] = input
toward input (Layer w b act@(Activator _ f _):ls) = toward z ls
    where
        u = (w #* input) #+ b
        z = f u

learn :: Int -> Double -> Network -> [Supervisor] -> Loss -> Network
learn 0 _ net _ _ = net
learn e alpha net spv loss = epoch e net
    where
        epoch :: Int -> Network -> Network
        epoch 0 net' = net'
        epoch e' net' = trace (printf "epoch: %d, loss: %.10f" (e-e'+1) test) $ epoch (e'-1) updated
            where
                updated = update net' spv

                test = (1.0 / fromIntegral (length spv)) * sum (map (\(i,a) -> loss (toward i updated) a) spv)

        update :: Network -> [Supervisor] -> Network
        update n [] = n
        update n ((i,a):ss) = update (snd (train i n)) ss
            where 
                train :: Matrix -> Network -> (Matrix, Network)
                train input [] = (input #- a, [])
                train input (Layer w b act@(Activator _ f df):ls) = (nextDelta', l':ls')
                    where
                        u = (w #* input) #+ b
                        z = f u
                        (delta', ls') = train z ls
                        delta = delta' @ df u
                        dw = delta >< input
                        db = delta
                        l' = Layer {
                            weight = w #- (alpha #* dw),
                            -- bias = b #- (alpha #* db),
                            bias = b,
                            activator = act
                        }     
                        nextDelta' = t w #* delta     
        
randomMatrix :: Int -> Int -> IO Matrix
randomMatrix r c = sequence $ replicate r (sequence $ replicate c (randomRIO (-1,1)))

randomVector :: Int -> IO Matrix
randomVector n = randomMatrix n 1

createNetwork :: [Int] -> IO Network
createNetwork [] = error "createNetwork: empty list"
createNetwork (x:[]) = return []
createNetwork (x:y:xs) = do
    rest <- createNetwork (y:xs)
    w <- randomMatrix y x
    b <- randomVector y
    let act = if null xs then softmax else sigmoid
    return (Layer w b act : rest)

sigmoid = Activator {
    activatorName = "sigmoid",
    function = map (map (\x -> 1 / (1 + exp (-x)))),
    derivative = map (map (\x -> let s = 1 / (1 + exp (-x)) in s * (1 - s)))
} :: Activator

softmax :: Activator
softmax = Activator {
    activatorName = "softmax",
    function = \m -> let maxVal = (maximum . m2v) m
                         exps = map (map (\x -> exp (x - maxVal))) m
                         sums = (sum . m2v) exps
                    in map (map (/sums)) exps,
    -- When combined with Cross-Entropy loss, the derivative of the loss with respect to the
    -- input of the softmax function is simply (output - target).
    -- The backpropagation in this code calculates the initial delta as (output - target)
    -- and then multiplies it by the activator's derivative.
    -- Therefore, the derivative here should be 1 to make the math work out.
    derivative = \m -> map (map (const 1.0)) m
} :: Activator

ans2m :: Int -> Matrix
ans2m n = case n of
    0 -> v2m [1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
    1 -> v2m [0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
    2 -> v2m [0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
    3 -> v2m [0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0]
    4 -> v2m [0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0]
    5 -> v2m [0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0]
    6 -> v2m [0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0]
    7 -> v2m [0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0]
    8 -> v2m [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0]
    9 -> v2m [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0]
    _ -> error "ans2m: out of range"

loss :: Loss
loss y d = sum $ map sum $ (y #- d) @ (y #- d)

ce :: Loss
ce y d = - sum (map sum (d @ (map (map (\x -> log (max x 10e-9))) y)))

-- mnistMain :: IO()
-- mnistMain = do
--     epc <- read <$> getLine :: IO Int
--     file <- BS.readFile "mnist.json"
--     initNetwork <- createNetwork [784, 128, 64, 32, 16, 10] :: IO Network

--     let maybeImages = decode file :: Maybe [MnistImage]
--     case maybeImages of
--         Nothing -> putStrLn "Failed to parse JSON."
--         Just images -> do
--             let supervisors = map (\(MnistImage l i) -> (v2m ((map ((/255.0) . fromIntegral) . concat) i), ans2m l)) images :: [Supervisor]
--                 trainedNetwork = learn epc 0.01 initNetwork ((take 1000) supervisors) ce

--             -- mapM_ print $ map (m2v . (`toward` trainedNetwork) . fst) (take 10 supervisors)
--             mapM_ (\(input, ans) -> let output = toward input initNetwork in print (ce output ans)) (take 10 supervisors)
--             BS.writeFile "network.json" (encode (map (\(Layer w b act) -> (w,b)) trainedNetwork))
--             mapM_ (\(input, ans) -> let output = toward input trainedNetwork in print (ce output ans)) (take 10 supervisors)

linear :: Activator
linear = Activator {
    activatorName = "linear",
    function = id,
    derivative = map (map (const 1.0))
} :: Activator

activatorByName :: String -> Activator
activatorByName "linear" = linear
activatorByName "sigmoid" = sigmoid
activatorByName "softmax" = softmax
activatorByName n = error ("activatorByName: unknown activator " ++ n)

corpus :: [[String]]
corpus =
    [ words "the cat sit on the table"
    , words "the cat look at the window"
    , words "the cat like fish and milk"
    , words "the cat eat fish every morning"
    , words "the cat sleep on a small bed"
    , words "the dog sit near the cat"
    , words "the dog like meat and milk"
    , words "the dog eat meat every morning"
    , words "the dog run in the garden"
    , words "the dog sleep near the house"
    , words "the boy have a cat"
    , words "the boy feed the cat every day"
    , words "the girl have a dog"
    , words "the girl feed the dog every morning"
    , words "the boy like the dog"
    , words "the girl like the cat"
    , words "the boy play with the dog in the garden"
    , words "the girl play with the cat in the house"
    , words "the cat follow the girl"
    , words "the dog follow the boy"
    , words "the boy go to school every morning"
    , words "the girl go to school with the boy"
    , words "the school be near the house"
    , words "the boy carry a book to school"
    , words "the girl carry a book and a bag"
    , words "the teacher read a book in the classroom"
    , words "the student read book at school"
    , words "the boy like history book"
    , words "the girl like science book"
    , words "the teacher like book about animal"
    , words "the classroom have many desk and chair"
    , words "the student sit at their desk"
    , words "the teacher stand near the board"
    , words "the boy write a sentence on the board"
    , words "the girl read the sentence"
    , words "the teacher ask a question"
    , words "the boy answer the question"
    , words "the girl ask another question"
    , words "the student listen to the teacher"
    , words "the teacher give the student a new book"
    , words "after school the boy go home"
    , words "the girl go home with her friend"
    , words "the boy put his book on the table"
    , words "the girl put her bag on the chair"
    , words "the cat sit under the table"
    , words "the dog wait near the door"
    , words "the boy give the cat some fish"
    , words "the girl give the dog some meat"
    , words "the cat eat the fish quickly"
    , words "the dog eat the meat quickly"
    , words "the family have dinner in the evening"
    , words "the mother cook rice and vegetable"
    , words "the father cook fish and meat"
    , words "the boy like rice and fish"
    , words "the girl like vegetable and bread"
    , words "the cat wait near the kitchen"
    , words "the dog wait near the table"
    , words "the mother give some fish to the cat"
    , words "the father give some meat to the dog"
    , words "the family eat dinner together"
    , words "in the morning the family eat breakfast"
    , words "the boy eat bread and milk"
    , words "the girl eat fruit and bread"
    , words "the father drink coffee"
    , words "the mother drink tea"
    , words "the cat drink milk"
    , words "the dog drink water"
    , words "after breakfast the boy clean the table"
    , words "the girl clean the kitchen"
    , words "the father open the window"
    , words "the mother open the door"
    , words "the cat go outside"
    , words "the dog follow the cat"
    , words "the garden be behind the house"
    , words "the garden have tree flower and grass"
    , words "the cat walk under a tree"
    , words "the dog run across the grass"
    , words "the boy play with a ball"
    , words "the girl look at the flower"
    , words "the boy throw the ball to the dog"
    , words "the dog catch the ball"
    , words "the girl call the cat"
    , words "the cat walk toward the girl"
    , words "the boy and the girl play in the garden"
    , words "sometimes the family walk to the park"
    , words "the park be close to the school"
    , words "the boy take a ball to the park"
    , words "the girl take a book to the park"
    , words "the dog run around the park"
    , words "the cat walk slowly beside the girl"
    , words "the boy sit under a tree and read his book"
    , words "the girl sit beside the boy and read her book"
    , words "the dog rest on the grass"
    , words "the cat rest near the tree"
    , words "the park have a small lake"
    , words "there be duck in the lake"
    , words "the boy watch the duck"
    , words "the girl watch the water"
    , words "the dog look at the duck"
    , words "the cat sit beside the lake"
    , words "the boy throw a small stick for the dog"
    , words "the dog run after the stick"
    , words "the girl take a picture of the lake"
    , words "the family walk around the lake before go home"
    , words "on rainy day the family stay inside the house"
    , words "the boy read a book in his room"
    , words "the girl read a book in the living room"
    , words "the mother make tea in the kitchen"
    , words "the father listen to music"
    , words "the cat sleep on the sofa"
    , words "the dog sleep under the table"
    , words "the boy read about animal"
    , words "the girl read about plant"
    , words "the mother read about cook"
    , words "the father read about history"
    , words "the boy have many book"
    , words "he keep his book on a shelf"
    , words "the girl also have many book"
    , words "she keep her book beside her bed"
    , words "the teacher give the boy a new science book"
    , words "the boy read the book after dinner"
    , words "the girl borrow the book from the boy"
    , words "she read the science book in the morning"
    , words "the boy and the girl talk about the book at school"
    , words "the teacher ask them about the book"
    , words "the science book have information about animal and plant"
    , words "the boy learn about cat and dog"
    , words "the girl learn about tree and flower"
    , words "the teacher show picture of animal"
    , words "the student look at the picture"
    , words "the boy ask about fish"
    , words "the girl ask about bird"
    , words "the teacher explain how animal live"
    , words "the student write note in their notebook"
    , words "the class talk about nature"
    , words "on saturday the family go to a market"
    , words "the mother buy vegetable"
    , words "the father buy fish"
    , words "the boy buy a small book"
    , words "the girl buy a new bag"
    , words "the market have many shop"
    , words "one shop sell bread"
    , words "another shop sell fruit"
    , words "a small store sell book"
    , words "the boy look at the book"
    , words "the girl look at the bag"
    , words "the family buy food for dinner"
    , words "after the market the family walk home"
    , words "the boy carry the book"
    , words "the girl carry the bag"
    , words "the father carry the fish"
    , words "the mother carry the vegetable"
    , words "the dog walk beside the father"
    , words "the cat wait at home"
    , words "when the family arrive the cat run to the door"
    , words "the dog enter the house"
    , words "the mother put the vegetable in the kitchen"
    , words "the father put the fish on the table"
    , words "in the afternoon the boy read his new book"
    , words "the girl read beside him"
    , words "the cat sleep near the book"
    , words "the dog sleep near the chair"
    , words "the boy read a story about a young boy and a dog"
    , words "the girl read a story about a girl and a cat"
    , words "the boy like the story"
    , words "the girl like the story"
    , words "they talk about the character"
    , words "they laugh together"
    , words "in the evening the father cook fish for dinner"
    , words "the mother cook vegetable and rice"
    , words "the boy set the table"
    , words "the girl put the plate on the table"
    , words "the cat wait near the kitchen"
    , words "the dog wait near the boy"
    , words "the family eat together"
    , words "after dinner the boy wash the dish"
    , words "the girl dry the dish"
    , words "the father clean the table"
    , words "the mother make tea"
    , words "before bed the boy read another book"
    , words "the girl write in her notebook"
    , words "the cat sleep on the bed"
    , words "the dog sleep near the door"
    , words "the house become quiet"
    , words "the mother turn off the light in the kitchen"
    , words "the father close the window"
    , words "the boy close his book"
    , words "the girl close her notebook"
    , words "everyone go to bed"
    , words "the next morning the sun be bright"
    , words "the boy open the window"
    , words "the girl open the door"
    , words "the cat go into the garden"
    , words "the dog run after the cat"
    , words "the boy take a ball outside"
    , words "the girl take a book outside"
    , words "they sit under the tree"
    , words "the boy read his book"
    , words "the girl read her book"
    , words "the cat sleep on the grass"
    , words "the dog play with the ball"
    , words "the boy and the girl often study together"
    , words "they read book together"
    , words "they ask question together"
    , words "they help each other with homework"
    , words "the boy be good at science"
    , words "the girl be good at history"
    , words "the boy help the girl with science"
    , words "the girl help the boy with history"
    , words "their teacher be happy with their work"
    , words "the student enjoy learn at school"
    , words "the boy want to become a scientist"
    , words "he like animal plant and nature"
    , words "the girl want to become a teacher"
    , words "she like book child and school"
    , words "they both like learn new thing"
    , words "they visit the library after school"
    , words "the library have many book"
    , words "the boy look for science book"
    , words "the girl look for history book"
    , words "they sit together and read quietly"
    , words "the library be near the park"
    , words "the library have a large window"
    , words "many student read book near the window"
    , words "the boy find a book about dog"
    , words "the girl find a book about cat"
    , words "they read the book together"
    , words "the boy learn about dog behavior"
    , words "the girl learn about cat behavior"
    , words "they talk about their pet"
    , words "they decide to write a short story about a cat and a dog"
    , words "the story be about a cat that live in a small house"
    , words "the cat have a good friend a dog"
    , words "the cat like fish"
    , words "the dog like meat"
    , words "they play in the garden every day"
    , words "one day the cat find a small bird near the tree"
    , words "the dog help the cat protect the bird"
    , words "the bird fly away after it become strong"
    , words "the cat and the dog be happy"
    , words "they return to the house together"
    , words "the boy write the story in his notebook"
    , words "the girl read the story and correct some word"
    , words "the boy read the story again"
    , words "the girl add a few sentence"
    , words "their teacher read the story at school"
    , words "the teacher like the story"
    , words "the student listen carefully"
    , words "the teacher say that good story need interesting character"
    , words "the boy and the girl decide to write another story"
    , words "they write a story about a boy a girl a cat and a dog"
    , words "the boy and the girl live in a small house"
    , words "the cat sleep on the bed"
    , words "the dog sleep near the door"
    , words "every morning the boy and the girl go to school"
    , words "after school they play in the garden"
    , words "at night they read book"
    , words "the cat and the dog always stay close to them"
    , words "the student learn many thing from book"
    , words "book can teach people about animal science history and nature"
    , words "the boy like science book because they explain how the world work"
    , words "the girl like history book because they explain how people live in the past"
    , words "their teacher tell them to read every day"
    , words "the boy and the girl follow the advice"
    , words "they read book every evening"
    , words "read become an important part of their life"
    , words "the boy read before school"
    , words "the girl read after dinner"
    , words "they sometimes read together in the library"
    , words "they sometimes read outside in the garden"
    , words "their cat sleep beside them"
    , words "their dog sit near them"
    , words "the family enjoy quiet evening with book tea and music"
    , words "the family also enjoy walk"
    , words "they walk to the park on sunny day"
    , words "they walk to the library after school"
    , words "they walk to the market on weekend"
    , words "the dog enjoy walk because he can run and smell new thing"
    , words "the cat prefer stay at home but sometimes she walk in the garden"
    , words "the boy like walk with the dog"
    , words "the girl like walk with the cat"
    , words "every day bring new experience"
    , words "the boy learn something new at school"
    , words "the girl discover a new book"
    , words "the parent cook new food"
    , words "the cat find a new place to sleep"
    , words "the dog find a new place to play"
    , words "the family talk about their day at dinner"
    , words "they listen to each other and share story"
    , words "the family be happy because they spend time together"
    , words "they eat together study together walk together and read together"
    , words "the boy and the girl enjoy school"
    , words "the parent enjoy their home"
    , words "the cat enjoy the garden"
    , words "the dog enjoy the park"
    , words "everyone have favorite thing but they enjoy many thing together"
    , words "at the end of each day the house become quiet again"
    , words "the book return to the shelf"
    , words "the plate return to the kitchen"
    , words "the toy return to their place"
    , words "the cat sleep on the bed"
    , words "the dog sleep near the door"
    , words "the boy close his book"
    , words "the girl close her notebook"
    , words "the parent turn off the light"
    , words "everyone rest and prepare for another day"
    ]

vocabulary :: [String]
vocabulary = nub (concat corpus)

vocabSize :: Int
vocabSize = length vocabulary

wordIndex :: String -> Int
wordIndex w = case elemIndex w vocabulary of
    Just i -> i
    Nothing -> error ("wordIndex: unknown word " ++ w)

oneHot :: Int -> Matrix
oneHot i = v2m [ if j == i then 1.0 else 0.0 | j <- [0 .. vocabSize - 1] ]

skipGramPairs :: Int -> [[String]] -> [Supervisor]
skipGramPairs window = concatMap sentencePairs
    where
        sentencePairs ws =
            [ (oneHot center, oneHot context)
            | let inds = map wordIndex ws; n = length inds
            , i <- [0 .. n - 1], j <- [max 0 (i - window) .. min (n - 1) (i + window)], j /= i
            , let center = inds !! i, let context = inds !! j
            ]

createSkipGramNetwork :: Int -> Int -> IO Network
createSkipGramNetwork vocab embedDim = do
    wIn <- randomMatrix embedDim vocab
    -- bIn <- randomVector embedDim
    let bIn = replicate embedDim [0.0]  -- Initialize bias for input layer to zero
    wOut <- randomMatrix vocab embedDim
    -- bOut <- randomVector vocab
    let bOut = replicate vocab [0.0]  -- Initialize bias for output layer to zero
    return [Layer wIn bIn linear, Layer wOut bOut softmax]

wordVector :: Network -> String -> [Double]
wordVector net w = transpose (weight (head net)) !! wordIndex w

cosineSimilarity :: [Double] -> [Double] -> Double
cosineSimilarity a b = dot / (normA * normB)
    where
        dot = sum (zipWith (*) a b)
        normA = sqrt (sum (map (^ (2 :: Int)) a))
        normB = sqrt (sum (map (^ (2 :: Int)) b))

nearestWords :: Network -> String -> Int -> [(String, Double)]
nearestWords net w n = take n sorted
    where
        vec = wordVector net w
        scored = [ (w', cosineSimilarity vec (wordVector net w')) | w' <- vocabulary, w' /= w ]
        sorted = sortBy (\(_, a) (_, b) -> compare b a) scored

nearestWordsFromVector :: Network -> [Double] -> Int -> [(String, Double)]
nearestWordsFromVector net vec n = take n sorted
    where
        scored = [ (w', cosineSimilarity vec (wordVector net w')) | w' <- vocabulary ]
        sorted = sortBy (\(_, a) (_, b) -> compare b a) scored

-- (|+|) :: String -> String -> [Double]
-- w1 |+| w2 = zipWith (+) (wordVector net w1) (wordVector net w2)
--     where
--         net = error "Network not available in this context. Use nearestWordsFromVector with a vector instead."

-- (|-|) :: String -> String -> [Double]
-- w1 |-| w2 = zipWith (-) (wordVector net w1) (wordVector net w2)
--     where
--         net = error "Network not available in this context. Use nearestWordsFromVector with a vector instead."

networkFile :: FilePath
networkFile = "network.json"

prompt :: String -> IO String
prompt msg = do
    putStr msg
    hFlush stdout
    getLine

main :: IO ()
main = do
    modeInput <- prompt "モードを選択してください (learn/use/list/add/sub): "
    case map toLower modeInput of
        "learn" -> learnMode
        "l"     -> learnMode
        "use"   -> useMode
        "u"     -> useMode
        "list"  -> useList
        "ls"    -> useList
        "add"   -> useAdditional
        "sub"   -> useSubtraction
        _       -> putStrLn "不明なモードです。"

learnMode :: IO ()
learnMode = do
    let embedDim = 32
        window = 1
        epochs = 20
        alpha = 0.02
        trainingPairs = skipGramPairs window corpus

    putStrLn ("vocabulary size: " ++ show vocabSize)
    putStrLn ("training pairs: " ++ show (length trainingPairs))

    initNetwork <- createSkipGramNetwork vocabSize embedDim
    let trainedNetwork = learn epochs alpha initNetwork trainingPairs ce

    saveNetwork networkFile trainedNetwork
    putStrLn ("学習済みネットワークを " ++ networkFile ++ " に保存しました。")

    mapM_
        (\w -> putStrLn (w ++ " ~ " ++ show (nearestWords trainedNetwork w 3)))
        vocabulary

useMode :: IO ()
useMode = do
    exists <- doesFileExist networkFile
    if not exists
        then putStrLn (networkFile ++ " が見つかりません。先に learn モードで学習してください。")
        else do
            net <- loadNetwork networkFile
            putStrLn (networkFile ++ " を読み込みました。")
            useLoop net

useLoop :: Network -> IO ()
useLoop net = do
    w <- prompt "単語を入力してください ('quit' で終了): "
    case w of
        "quit" -> return ()
        "" -> useLoop net
        _
            | w `elem` vocabulary -> do
                putStrLn (w ++ " ~ " ++ show (nearestWords net w 5))
                useLoop net
            | otherwise -> do
                putStrLn ("語彙にない単語です: " ++ w)
                useLoop net

useList :: IO ()
useList = do
    exists <- doesFileExist networkFile
    if not exists
        then putStrLn (networkFile ++ " が見つかりません。先に learn モードで学習してください。")
        else do
            net <- loadNetwork networkFile
            putStrLn (networkFile ++ " を読み込みました。")
            mapM_
                (\w -> putStrLn (w ++ " ~ " ++ show (nearestWords net w 3)))
                vocabulary

useAdditional :: IO ()
useAdditional = do
    exists <- doesFileExist networkFile
    if not exists
        then putStrLn (networkFile ++ " が見つかりません。先に learn モードで学習してください。")
        else do
            net <- loadNetwork networkFile
            putStrLn (networkFile ++ " を読み込みました。")

            let (|+|) :: String -> String -> [Double]
                w1 |+| w2 = zipWith (+) (wordVector net w1) (wordVector net w2)

            w1 <- prompt "最初の単語を入力してください: "
            w2 <- prompt "次の単語を入力してください: "
            if w1 `elem` vocabulary && w2 `elem` vocabulary
                then do
                    let vec = w1 |+| w2
                    putStrLn ("ベクトルの和の近傍単語: " ++ show (nearestWordsFromVector net vec 5))
                else putStrLn "語彙にない単語が含まれています。" 

useSubtraction :: IO ()
useSubtraction = do
    exists <- doesFileExist networkFile
    if not exists
        then putStrLn (networkFile ++ " が見つかりません。先に learn モードで学習してください。")
        else do
            net <- loadNetwork networkFile
            putStrLn (networkFile ++ " を読み込みました。")

            let (|-|) :: String -> String -> [Double]
                w1 |-| w2 = zipWith (-) (wordVector net w1) (wordVector net w2)

            w1 <- prompt "最初の単語を入力してください: "
            w2 <- prompt "次の単語を入力してください: "
            if w1 `elem` vocabulary && w2 `elem` vocabulary
                then do
                    let vec = w1 |-| w2
                    putStrLn ("ベクトルの差の近傍単語: " ++ show (nearestWordsFromVector net vec 5))
                else putStrLn "語彙にない単語が含まれています。"