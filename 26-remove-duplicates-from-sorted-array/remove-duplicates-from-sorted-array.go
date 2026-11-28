func removeDuplicates(nums []int) int {
    n := len(nums);
    curr := 0;

    for i := 0; i < n; i++ {
        if (nums[i] != nums[curr]) {
            curr += 1;
            nums[curr] = nums[i];
        }
    }
    return curr + 1;
}