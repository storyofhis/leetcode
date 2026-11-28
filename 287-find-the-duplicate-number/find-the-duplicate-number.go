func findDuplicate(nums []int) int {
    value := make(map[int]bool)
    n := len(nums)
    for i := 0; i < n; i++ {
        if (value[nums[i]]) {
            return nums[i];
        }
        value[nums[i]] = true
    } 
    return 0
}