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
                            bias = b #- (alpha #* db),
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
    [ words "the cat sits on the table"
    , words "the cat looks at the window"
    , words "the cat likes fish and milk"
    , words "the cat eats fish every morning"
    , words "the cat sleeps on a small bed"
    , words "the dog sits near the cat"
    , words "the dog likes meat and milk"
    , words "the dog eats meat every morning"
    , words "the dog runs in the garden"
    , words "the dog sleeps near the house"
    , words "the boy has a cat"
    , words "the boy feeds the cat every day"
    , words "the girl has a dog"
    , words "the girl feeds the dog every morning"
    , words "the boy likes the dog"
    , words "the girl likes the cat"
    , words "the boy plays with the dog in the garden"
    , words "the girl plays with the cat in the house"
    , words "the cat follows the girl"
    , words "the dog follows the boy"
    , words "the boy goes to school every morning"
    , words "the girl goes to school with the boy"
    , words "the school is near the house"
    , words "the boy carries a book to school"
    , words "the girl carries a book and a bag"
    , words "the teacher reads a book in the classroom"
    , words "the students read books at school"
    , words "the boy likes history books"
    , words "the girl likes science books"
    , words "the teacher likes books about animals"
    , words "the classroom has many desks and chairs"
    , words "the students sit at their desks"
    , words "the teacher stands near the board"
    , words "the boy writes a sentence on the board"
    , words "the girl reads the sentence"
    , words "the teacher asks a question"
    , words "the boy answers the question"
    , words "the girl asks another question"
    , words "the students listen to the teacher"
    , words "the teacher gives the students a new book"
    , words "after school the boy goes home"
    , words "the girl goes home with her friend"
    , words "the boy puts his book on the table"
    , words "the girl puts her bag on the chair"
    , words "the cat sits under the table"
    , words "the dog waits near the door"
    , words "the boy gives the cat some fish"
    , words "the girl gives the dog some meat"
    , words "the cat eats the fish quickly"
    , words "the dog eats the meat quickly"
    , words "the family has dinner in the evening"
    , words "the mother cooks rice and vegetables"
    , words "the father cooks fish and meat"
    , words "the boy likes rice and fish"
    , words "the girl likes vegetables and bread"
    , words "the cat waits near the kitchen"
    , words "the dog waits near the table"
    , words "the mother gives some fish to the cat"
    , words "the father gives some meat to the dog"
    , words "the family eats dinner together"
    , words "in the morning the family eats breakfast"
    , words "the boy eats bread and milk"
    , words "the girl eats fruit and bread"
    , words "the father drinks coffee"
    , words "the mother drinks tea"
    , words "the cat drinks milk"
    , words "the dog drinks water"
    , words "after breakfast the boy cleans the table"
    , words "the girl cleans the kitchen"
    , words "the father opens the window"
    , words "the mother opens the door"
    , words "the cat goes outside"
    , words "the dog follows the cat"
    , words "the garden is behind the house"
    , words "the garden has trees flowers and grass"
    , words "the cat walks under a tree"
    , words "the dog runs across the grass"
    , words "the boy plays with a ball"
    , words "the girl looks at the flowers"
    , words "the boy throws the ball to the dog"
    , words "the dog catches the ball"
    , words "the girl calls the cat"
    , words "the cat walks toward the girl"
    , words "the boy and the girl play in the garden"
    , words "sometimes the family walks to the park"
    , words "the park is close to the school"
    , words "the boy takes a ball to the park"
    , words "the girl takes a book to the park"
    , words "the dog runs around the park"
    , words "the cat walks slowly beside the girl"
    , words "the boy sits under a tree and reads his book"
    , words "the girl sits beside the boy and reads her book"
    , words "the dog rests on the grass"
    , words "the cat rests near the tree"
    , words "the park has a small lake"
    , words "there are ducks in the lake"
    , words "the boy watches the ducks"
    , words "the girl watches the water"
    , words "the dog looks at the ducks"
    , words "the cat sits beside the lake"
    , words "the boy throws a small stick for the dog"
    , words "the dog runs after the stick"
    , words "the girl takes a picture of the lake"
    , words "the family walks around the lake before going home"
    , words "on rainy days the family stays inside the house"
    , words "the boy reads a book in his room"
    , words "the girl reads a book in the living room"
    , words "the mother makes tea in the kitchen"
    , words "the father listens to music"
    , words "the cat sleeps on the sofa"
    , words "the dog sleeps under the table"
    , words "the boy reads about animals"
    , words "the girl reads about plants"
    , words "the mother reads about cooking"
    , words "the father reads about history"
    , words "the boy has many books"
    , words "he keeps his books on a shelf"
    , words "the girl also has many books"
    , words "she keeps her books beside her bed"
    , words "the teacher gives the boy a new science book"
    , words "the boy reads the book after dinner"
    , words "the girl borrows the book from the boy"
    , words "she reads the science book in the morning"
    , words "the boy and the girl talk about the book at school"
    , words "the teacher asks them about the book"
    , words "the science book has information about animals and plants"
    , words "the boy learns about cats and dogs"
    -- , words "the girl learns about trees and flowers"
    -- , words "the teacher shows pictures of animals"
    -- , words "the students look at the pictures"
    -- , words "the boy asks about fish"
    -- , words "the girl asks about birds"
    -- , words "the teacher explains how animals live"
    -- , words "the students write notes in their notebooks"
    -- , words "the class talks about nature"
    -- , words "on saturday the family goes to a market"
    -- , words "the mother buys vegetables"
    -- , words "the father buys fish"
    -- , words "the boy buys a small book"
    -- , words "the girl buys a new bag"
    -- , words "the market has many shops"
    -- , words "one shop sells bread"
    -- , words "another shop sells fruit"
    -- , words "a small store sells books"
    -- , words "the boy looks at the books"
    -- , words "the girl looks at the bags"
    -- , words "the family buys food for dinner"
    -- , words "after the market the family walks home"
    -- , words "the boy carries the book"
    -- , words "the girl carries the bag"
    -- , words "the father carries the fish"
    -- , words "the mother carries the vegetables"
    -- , words "the dog walks beside the father"
    -- , words "the cat waits at home"
    -- , words "when the family arrives the cat runs to the door"
    -- , words "the dog enters the house"
    -- , words "the mother puts the vegetables in the kitchen"
    -- , words "the father puts the fish on the table"
    -- , words "in the afternoon the boy reads his new book"
    -- , words "the girl reads beside him"
    -- , words "the cat sleeps near the books"
    -- , words "the dog sleeps near the chair"
    -- , words "the boy reads a story about a young boy and a dog"
    -- , words "the girl reads a story about a girl and a cat"
    -- , words "the boy likes the story"
    -- , words "the girl likes the story"
    -- , words "they talk about the characters"
    -- , words "they laugh together"
    -- , words "in the evening the father cooks fish for dinner"
    -- , words "the mother cooks vegetables and rice"
    -- , words "the boy sets the table"
    -- , words "the girl puts the plates on the table"
    -- , words "the cat waits near the kitchen"
    -- , words "the dog waits near the boy"
    -- , words "the family eats together"
    -- , words "after dinner the boy washes the dishes"
    -- , words "the girl dries the dishes"
    -- , words "the father cleans the table"
    -- , words "the mother makes tea"
    -- , words "before bed the boy reads another book"
    -- , words "the girl writes in her notebook"
    -- , words "the cat sleeps on the bed"
    -- , words "the dog sleeps near the door"
    -- , words "the house becomes quiet"
    -- , words "the mother turns off the light in the kitchen"
    -- , words "the father closes the window"
    -- , words "the boy closes his book"
    -- , words "the girl closes her notebook"
    -- , words "everyone goes to bed"
    -- , words "the next morning the sun is bright"
    -- , words "the boy opens the window"
    -- , words "the girl opens the door"
    -- , words "the cat goes into the garden"
    -- , words "the dog runs after the cat"
    -- , words "the boy takes a ball outside"
    -- , words "the girl takes a book outside"
    -- , words "they sit under the tree"
    -- , words "the boy reads his book"
    -- , words "the girl reads her book"
    -- , words "the cat sleeps on the grass"
    -- , words "the dog plays with the ball"
    -- , words "the boy and the girl often study together"
    -- , words "they read books together"
    -- , words "they ask questions together"
    -- , words "they help each other with homework"
    -- , words "the boy is good at science"
    -- , words "the girl is good at history"
    -- , words "the boy helps the girl with science"
    -- , words "the girl helps the boy with history"
    -- , words "their teacher is happy with their work"
    -- , words "the students enjoy learning at school"
    -- , words "the boy wants to become a scientist"
    -- , words "he likes animals plants and nature"
    -- , words "the girl wants to become a teacher"
    -- , words "she likes books children and school"
    -- , words "they both like learning new things"
    -- , words "they visit the library after school"
    -- , words "the library has many books"
    -- , words "the boy looks for science books"
    -- , words "the girl looks for history books"
    -- , words "they sit together and read quietly"
    -- , words "the library is near the park"
    -- , words "the library has a large window"
    -- , words "many students read books near the window"
    -- , words "the boy finds a book about dogs"
    -- , words "the girl finds a book about cats"
    -- , words "they read the books together"
    -- , words "the boy learns about dog behavior"
    -- , words "the girl learns about cat behavior"
    -- , words "they talk about their pets"
    -- , words "they decide to write a short story about a cat and a dog"
    -- , words "the story is about a cat that lives in a small house"
    -- , words "the cat has a good friend a dog"
    -- , words "the cat likes fish"
    -- , words "the dog likes meat"
    -- , words "they play in the garden every day"
    -- , words "one day the cat finds a small bird near the tree"
    -- , words "the dog helps the cat protect the bird"
    -- , words "the bird flies away after it becomes strong"
    -- , words "the cat and the dog are happy"
    -- , words "they return to the house together"
    -- , words "the boy writes the story in his notebook"
    -- , words "the girl reads the story and corrects some words"
    -- , words "the boy reads the story again"
    -- , words "the girl adds a few sentences"
    -- , words "their teacher reads the story at school"
    -- , words "the teacher likes the story"
    -- , words "the students listen carefully"
    -- , words "the teacher says that good stories need interesting characters"
    -- , words "the boy and the girl decide to write another story"
    -- , words "they write a story about a boy a girl a cat and a dog"
    -- , words "the boy and the girl live in a small house"
    -- , words "the cat sleeps on the bed"
    -- , words "the dog sleeps near the door"
    -- , words "every morning the boy and the girl go to school"
    -- , words "after school they play in the garden"
    -- , words "at night they read books"
    -- , words "the cat and the dog always stay close to them"
    -- , words "the students learn many things from books"
    -- , words "books can teach people about animals science history and nature"
    -- , words "the boy likes science books because they explain how the world works"
    -- , words "the girl likes history books because they explain how people lived in the past"
    -- , words "their teacher tells them to read every day"
    -- , words "the boy and the girl follow the advice"
    -- , words "they read books every evening"
    -- , words "reading becomes an important part of their lives"
    -- , words "the boy reads before school"
    -- , words "the girl reads after dinner"
    -- , words "they sometimes read together in the library"
    -- , words "they sometimes read outside in the garden"
    -- , words "their cat sleeps beside them"
    -- , words "their dog sits near them"
    -- , words "the family enjoys quiet evenings with books tea and music"
    -- , words "the family also enjoys walking"
    -- , words "they walk to the park on sunny days"
    -- , words "they walk to the library after school"
    -- , words "they walk to the market on weekends"
    -- , words "the dog enjoys walking because he can run and smell new things"
    -- , words "the cat prefers staying at home but sometimes she walks in the garden"
    -- , words "the boy likes walking with the dog"
    -- , words "the girl likes walking with the cat"
    -- , words "every day brings new experiences"
    -- , words "the boy learns something new at school"
    -- , words "the girl discovers a new book"
    -- , words "the parents cook new food"
    -- , words "the cat finds a new place to sleep"
    -- , words "the dog finds a new place to play"
    -- , words "the family talks about their day at dinner"
    -- , words "they listen to each other and share stories"
    -- , words "the family is happy because they spend time together"
    -- , words "they eat together study together walk together and read together"
    -- , words "the boy and the girl enjoy school"
    -- , words "the parents enjoy their home"
    -- , words "the cat enjoys the garden"
    -- , words "the dog enjoys the park"
    -- , words "everyone has favorite things but they enjoy many things together"
    -- , words "at the end of each day the house becomes quiet again"
    -- , words "the books return to the shelves"
    -- , words "the plates return to the kitchen"
    -- , words "the toys return to their places"
    -- , words "the cat sleeps on the bed"
    -- , words "the dog sleeps near the door"
    -- , words "the boy closes his book"
    -- , words "the girl closes her notebook"
    -- , words "the parents turn off the lights"
    -- , words "everyone rests and prepares for another day"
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
    bIn <- randomVector embedDim
    wOut <- randomMatrix vocab embedDim
    bOut <- randomVector vocab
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

networkFile :: FilePath
networkFile = "network.json"

prompt :: String -> IO String
prompt msg = do
    putStr msg
    hFlush stdout
    getLine

main :: IO ()
main = do
    modeInput <- prompt "モードを選択してください (learn/use/list): "
    case map toLower modeInput of
        "learn" -> learnMode
        "l"     -> learnMode
        "use"   -> useMode
        "u"     -> useMode
        "list"  -> useList
        "ls"    -> useList
        _       -> putStrLn "不明なモードです。"

learnMode :: IO ()
learnMode = do
    let embedDim = 32
        window = 2
        epochs = 100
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