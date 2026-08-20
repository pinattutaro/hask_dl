{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE TypeSynonymInstances #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE InstanceSigs #-}
{-# LANGUAGE FunctionalDependencies #-}
{-# LANGUAGE OverloadedStrings #-}

module Main where

import Data.List (elemIndex, transpose)
import Debug.Trace (trace)
import Text.Printf (printf)
import System.Random (randomRIO)
import Data.Aeson
import qualified Data.ByteString.Char8 as BS

type Matrix = [[Double]]
type Network = [Layer]

data Activator = Activator {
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
toward input (Layer w b act@(Activator f _):ls) = toward z ls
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
                train input (Layer w b act@(Activator f df):ls) = (nextDelta', l':ls')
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
    function = map (map (\x -> 1 / (1 + exp (-x)))),
    derivative = map (map (\x -> let s = 1 / (1 + exp (-x)) in s * (1 - s)))
} :: Activator

softmax :: Activator
softmax = Activator {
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

-- main :: IO()
-- main = do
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

randomInt :: Int -> Int -> IO Int
randomInt a b = randomRIO (a, b)

main :: IO()
main = do
    -- putStrLn "select mode: 1. encode, 2. decode"
    -- mode <- read <$> getLine :: IO Int

    let g = [[1,0,0,0,1,1,0]
            ,[0,1,0,0,0,1,1]
            ,[0,0,1,0,1,0,1]
            ,[0,0,0,1,1,1,1]] :: Matrix
        ht = t [[1,0,1,1,1,0,0]
                ,[1,1,0,1,0,1,0]
                ,[0,1,1,1,0,0,1]] :: Matrix
        r = [[1,0,0,0]
            ,[0,1,0,0]
            ,[0,0,1,0]
            ,[0,0,0,1]
            ,[0,0,0,0]
            ,[0,0,0,0]
            ,[0,0,0,0]] :: Matrix 

    -- case mode of
    --     1 -> do
    --         -- putStr "input(dim 4): "
    --         b <- t . v2m . map read . words <$> getLine :: IO Matrix

    --         let c = map ((`mod` 2) . floor) $ concat $ b #* g

    --         print c

    --     2 -> do
    --         input <- map read . words <$> getLine :: IO [Double]
    --         let c' = t . v2m $ input :: Matrix
    --             bht = map (\x -> fromIntegral ((floor x) `mod` 2)) $ concat $ c' #* ht :: [Double]
    --             ind = elemIndex bht ht
    --             c = case ind of
    --                 Just i -> take i input ++ [fromIntegral (((floor (input !! i) + 1) `mod` 2))] ++ drop (i + 1) input
    --                 Nothing -> input
    --         print $ map floor c
    --         print $ map floor  $ m2v $ ((t . v2m) c) #* r
            
    --     _ -> do
    --         putStrLn "invalid mode"


    ep <- randomInt 0 6
    b <- t . v2m . map read . words <$> getLine :: IO Matrix

    let c = map (fromIntegral . (`mod` 2) . floor) $ concat $ b #* g :: [Double]
        c' =  take ep c ++ [fromIntegral $ (floor ((c !! ep) + 1) `mod` 2)] ++ drop (ep + 1) c :: [Double]
    
    putStrLn $ printf "encoded : %s" ((show . map floor) c)
    putStrLn $ printf "sended  : %s" ((show . map floor) c')

    let bht = map (\x -> fromIntegral (floor x `mod` 2)) $ concat $ (t . v2m) c' #* ht
    -- putStrLn $ printf "error pos"
        
    let ind = elemIndex bht ht

    case ind of
        Just i -> do
            putStrLn $ printf "error pos: %d" (i+1)
            let c'' = take i c' ++ [fromIntegral $ (floor ((c' !! i) + 1) `mod` 2)] ++ drop (i + 1) c' :: [Double]

            putStrLn $ printf "modified: %s" ((show . map floor) c'')

            let b' = map floor $ m2v $ (t . v2m) c'' #* r
            putStrLn $ printf "decoded : %s" (show b')
            -- print c''
        Nothing -> do
            putStrLn "no error"
            print $ map floor c'

    
    -- print bht