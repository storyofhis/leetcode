func minMoves(nums []int) int {
    mx := nums[0]
    for _, x := range nums {
        mx = max(mx, x)
    }
    ans := 0
    for _, x := range nums {
        fmt.Println("mx - x :", mx - x)
        ans += mx - x
    }
    return ans
}